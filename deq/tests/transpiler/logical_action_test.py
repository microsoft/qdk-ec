"""Declared logical channels constrain synthesis, including signs and readouts."""

from pathlib import Path

import pytest
from deqagram import CodeDefinition, DeqFile, GadgetDefinition, PropagateStatement

from deq.circuit.parser import parse, parse_file, render_and_parse_file
from deq.transpiler.jit_annotate import annotate
from deq.transpiler.jit_library_builder import build_jit_library
from deq.transpiler.loss.model_none import NoLossModel

QUBIT = "CODE Q [[1,1]] { LOGICAL X0 Z0 }\n"


def _build(source: str):
    return build_jit_library(parse(source), loss_model=NoLossModel())


def _entries(matrix):
    return set(zip(matrix.i, matrix.j))


@pytest.mark.parametrize(
    "preparation", ["R 0", "R 0 X 0", "RX 0", "RX 0 Z 0", "RY 0", "RY 0 X 0"]
)
def test_signed_preparation(preparation):
    library = _build(QUBIT + f"""
        GADGET Prep {{ {preparation} OUTPUT Q 0 }}
        ACTION {{ {preparation} OUTPUT Q 0 }}
    """)
    assert not _entries(library.gadget_types[0].base.correction_propagation)


def test_preparation_can_request_a_virtual_pauli():
    library = _build(QUBIT + """
        GADGET Prep { R 0 OUTPUT Q 0 }
        ACTION { R 0 X 0 OUTPUT Q 0 }
    """)
    assert _entries(library.gadget_types[0].base.correction_propagation) == {(1, 0)}


@pytest.mark.parametrize(
    "gate", ["I", "H", "S", "S_DAG", "X", "Y", "Z", "SQRT_X", "SQRT_Y"]
)
def test_single_qubit_clifford(gate):
    library = _build(QUBIT + f"""
        GADGET Gate {{ INPUT Q 0 {gate} 0 OUTPUT Q 0 }}
        ACTION {{ INPUT Q 0 {gate} 0 OUTPUT Q 0 }}
    """)
    assert all(
        column < 2
        for _, column in _entries(library.gadget_types[0].base.correction_propagation)
    )


@pytest.mark.parametrize("gate", ["CX", "CZ", "SWAP", "ISWAP", "SQRT_YY"])
def test_two_qubit_clifford(gate):
    _build(QUBIT + f"""
        GADGET Gate {{ INPUT Q 0 INPUT Q 1 {gate} 0 1 OUTPUT Q 0 OUTPUT Q 1 }}
        ACTION {{ INPUT Q 0 INPUT Q 1 {gate} 0 1 OUTPUT Q 0 OUTPUT Q 1 }}
    """)


@pytest.mark.parametrize(
    "physical,logical", [("H 0", "I 0"), ("M 0", "I 0"), ("I 0", "M 0")]
)
def test_incompatible_channel_is_an_error(physical, logical):
    readout = "READOUT M0" if logical.startswith("M") else ""
    source = QUBIT + f"""
        GADGET Wrong {{ INPUT Q 0 {physical} {readout} OUTPUT Q 0 }}
        ACTION {{ INPUT Q 0 {logical} OUTPUT Q 0 }}
    """
    with pytest.raises(ValueError):
        _build(source)


def test_joint_measurement_retains_its_outcome():
    library = _build(QUBIT + """
        GADGET Merge {
            INPUT Q 0 INPUT Q 1 MZZ 0 1 READOUT M0 OUTPUT Q 0 OUTPUT Q 1
        } ACTION {
            INPUT Q 0 INPUT Q 1 MZZ 0 1 OUTPUT Q 0 OUTPUT Q 1
        }
    """)
    gadget = library.gadget_types[0].base
    assert _entries(gadget.correction_propagation) == {
        (index, index) for index in range(4)
    }
    assert not _entries(gadget.physical_correction)


def test_wrong_readout_is_rejected():
    with pytest.raises(ValueError, match="ACTION"):
        _build(QUBIT + """
            GADGET Measure { INPUT Q 0 MPAD 0 M 0 READOUT M0 }
            ACTION { INPUT Q 0 M 0 }
        """)


def test_teleportation_without_overrides():
    library = _build(QUBIT + """
        GADGET Teleport {
            INPUT Q 0 R 1 2 H 1 CX 1 2 CX 0 1 H 0 M 0 1 OUTPUT Q 2
        } ACTION { INPUT Q 0 OUTPUT Q 0 }
    """)
    gadget = library.gadget_types[0].base
    assert _entries(gadget.correction_propagation) == {(0, 0), (1, 1)}
    assert _entries(gadget.physical_correction) == {(0, 0), (1, 1)}


@pytest.mark.parametrize(
    "override",
    [
        "VIRTUAL LX0",
        "CONDITIONAL M0 LX0",
    ],
)
def test_action_rejects_frame_overrides(override):
    with pytest.raises(ValueError, match="ACTION cannot be combined"):
        _build(QUBIT + f"""
            GADGET G {{ INPUT Q 0 MPAD 0 OUTPUT Q 0 {override} }}
            ACTION {{ INPUT Q 0 OUTPUT Q 0 }}
        """)


def test_annotation_retains_action_and_is_recompilable():
    source = QUBIT + """
        GADGET Prep { R 0 X 0 OUTPUT Q 0 }
        ACTION { R 0 X 0 OUTPUT Q 0 }
    """
    original = _build(source)
    annotated = annotate(parse(source), loss_model=NoLossModel())
    assert "} ACTION {" in annotated
    assert "    PROPAGATE" in annotated
    assert "# PROPAGATE" not in annotated
    rebuilt = _build(annotated)
    assert (
        rebuilt.gadget_types[0].base.correction_propagation
        == original.gadget_types[0].base.correction_propagation
    )


def test_lattice_surgery_declared_mzz():
    path = (
        Path(__file__).parents[2]
        / "documents/tutorial/examples/lattice-surgery/00_lattice_surgery_library.deq"
    )
    source = parse_file(path)
    definitions = []
    for definition in source.definitions:
        if isinstance(definition, CodeDefinition):
            definitions.append(definition)
        elif isinstance(definition, GadgetDefinition) and definition.name == "MZZ":
            definition.body = [
                statement
                for statement in definition.body
                if not isinstance(statement, PropagateStatement)
            ]
            action = parse("""
                GADGET Ideal {} ACTION {
                    INPUT SurfaceCode 0 INPUT SurfaceCode 1 MZZ 0 1
                    OUTPUT SurfaceCode 0 OUTPUT SurfaceCode 1
                }
            """).definitions[0]
            assert isinstance(action, GadgetDefinition)
            definition.action = action.action
            definitions.append(definition)
    library = build_jit_library(
        DeqFile(definitions=definitions), loss_model=NoLossModel()
    )
    assert library.gadget_types[0].base.name == "MZZ"


@pytest.mark.parametrize(
    "filename",
    [
        "floquet/floquet.deq",
        "lattice-surgery/00_lattice_surgery_library.deq",
    ],
)
def test_encoded_actions_and_annotation_roundtrip(filename):
    path = Path(__file__).parents[2] / "documents/tutorial/examples" / filename
    source = render_and_parse_file(path, mako_defs={"p": "0.001"})
    source.definitions = [
        definition
        for definition in source.definitions
        if isinstance(definition, (CodeDefinition, GadgetDefinition))
    ]
    assert all(
        definition.action is not None
        for definition in source.definitions
        if isinstance(definition, GadgetDefinition)
    )
    library = build_jit_library(source, loss_model=NoLossModel())
    annotated = annotate(source, loss_model=NoLossModel())
    rebuilt = _build(annotated)
    for original, restored in zip(
        library.gadget_types, rebuilt.gadget_types, strict=True
    ):
        assert (
            original.base.correction_propagation == restored.base.correction_propagation
        )
        assert original.base.physical_correction == restored.base.physical_correction
        assert original.base.readout_propagation == restored.base.readout_propagation


def test_readout_correlations_are_audited():
    with pytest.raises(ValueError, match="readout correlations"):
        _build("""
            GADGET Random {
                RX 0 M 0 READOUT M0 READOUT M0
            } ACTION {
                RX 0 M 0 RX 0 M 0
            }
        """)


@pytest.mark.parametrize(
    "source",
    [
        "GADGET G {} ACTION {} ACTION {}",
        "ACTION {}",
    ],
)
def test_action_attachment_errors(source):
    with pytest.raises(SyntaxError):
        parse(source)


@pytest.mark.parametrize(
    "action,message",
    [
        ("INPUT Q 0 1 OUTPUT Q 0", "logical qubit indices"),
        ("INPUT Missing 0 OUTPUT Q 0", "codes and port order"),
        ("INPUT Q 0 M 0 OUTPUT Q 0", "READOUTs"),
        ("INPUT Q 0 X_ERROR(0.1) 0 OUTPUT Q 0", "does not support"),
        ("INPUT Q 0 T 0 OUTPUT Q 0", "non-Clifford.*omit ACTION.*PROPAGATE"),
        ("INPUT Q 0 VIRTUAL LX0 OUTPUT Q 0", "only ports"),
    ],
)
def test_invalid_action_is_an_error(action, message):
    with pytest.raises(ValueError, match=message):
        _build(QUBIT + f"GADGET G {{ INPUT Q 0 OUTPUT Q 0 }} ACTION {{ {action} }}")


def test_empty_action():
    _build("GADGET G {} ACTION {}")


@pytest.mark.parametrize("selection", ["PRESELECT M0 1", "PRESELECT rec[-1] 1"])
def test_postselected_preparation(selection):
    source = QUBIT + f"""
        GADGET Prep {{ RX 0 M 0 {selection} OUTPUT Q 0 }}
        ACTION {{ R 0 X 0 OUTPUT Q 0 }}
    """
    gadget = _build(source).gadget_types[0].base
    assert not _entries(gadget.correction_propagation)
    assert not _entries(gadget.physical_correction)


def test_impossible_preselection_is_rejected():
    with pytest.raises(ValueError, match="ACTION"):
        _build(QUBIT + """
            GADGET Prep { R 0 M 0 PRESELECT M0 1 OUTPUT Q 0 }
            ACTION { R 0 OUTPUT Q 0 }
        """)


def test_joint_postselected_preparation():
    _build(QUBIT + """
        GADGET Bell {
            RX 0 1 MZZ 0 1 PRESELECT M0 OUTPUT Q 0 OUTPUT Q 1
        } ACTION {
            RX 0 R 1 CX 0 1 OUTPUT Q 0 OUTPUT Q 1
        }
    """)


def test_unretained_measurement_preserves_populations():
    library = _build(QUBIT + """
        GADGET Dephase { INPUT Q 0 M 0 OUTPUT Q 0 }
        ACTION { INPUT Q 0 RX 1 CZ 1 0 R 1 OUTPUT Q 0 }
    """)
    assert (1, 1) in _entries(library.gadget_types[0].base.correction_propagation)


@pytest.mark.parametrize(
    "rotation", ["T", "T_DAG", "R_Z(0.25)", "R_Z(-0.25)", "R_Z(0.5)"]
)
def test_non_clifford_preparation_contract_is_rejected(rotation):
    with pytest.raises(ValueError, match="Prep.*ACTION.*non-Clifford.*PROPAGATE"):
        _build(QUBIT + f"""
            GADGET Prep {{ RX 7 {rotation} 7 DEPOLARIZE1(0.001) 7 OUTPUT Q 7 }}
            ACTION {{ RX 0 {rotation} 0 OUTPUT Q 0 }}
        """)


@pytest.mark.parametrize("decorator", ["", "@SIMULATE_ONLY", "@DECODE_ONLY"])
def test_clifford_action_cannot_hide_a_non_clifford_implementation(decorator):
    with pytest.raises(ValueError, match="ACTION.*non-Clifford"):
        _build(QUBIT + f"""
            GADGET Prep {{ RX 0 REPEAT 2 {{ {decorator} T 0 }} OUTPUT Q 0 }}
            ACTION {{ RX 0 OUTPUT Q 0 }}
        """)


def test_empty_action_does_not_bypass_non_clifford_rejection():
    with pytest.raises(ValueError, match="ACTION.*non-Clifford"):
        _build("GADGET G { RX 0 T 0 MX 0 } ACTION {}")


def test_non_clifford_readout_contract_is_rejected():
    with pytest.raises(ValueError, match="ACTION.*non-Clifford"):
        _build("""
            GADGET Rotate {
                RX 0 1 R_ZZ(0.125) 0 1 MPP X0*X1 READOUT M0
            } ACTION {
                RX 4 5 R_ZZ(0.125) 4 5 MPP X4*X5
            }
        """)


def test_non_clifford_preparation_without_action_keeps_explicit_propagation():
    library = _build(QUBIT + """
        GADGET Prep {
            RX 0 T 0 OUTPUT Q 0
            PROPAGATE OUT0.LX0 FROM
            PROPAGATE OUT0.LZ0 FROM
        }
    """)
    assert not _entries(library.gadget_types[0].base.correction_propagation)


def test_encoded_non_clifford_preparation_requires_manual_rules_without_action():
    source = """
        CODE Rep [[2,1]] { LOGICAL X0*X1 Z0 STABILIZER Z0*Z1 }
        GADGET Prep {
            RX 0 R 1 CX 0 1 T 0 OUTPUT Rep 0 1
            PROPAGATE OUT0.LX0 FROM
            PROPAGATE OUT0.LZ0 FROM
        }
    """
    library = _build(source)
    assert not _entries(library.gadget_types[0].base.correction_propagation)
    with pytest.raises(ValueError, match="ACTION.*non-Clifford.*PROPAGATE"):
        _build(source + "ACTION { RX 0 T 0 OUTPUT Rep 0 }")


@pytest.mark.parametrize("decorator", ["", "@SIMULATE_ONLY", "@DECODE_ONLY"])
def test_composite_action_rejects_non_clifford_children(decorator):
    with pytest.raises(ValueError, match="ACTION.*non-Clifford"):
        _build(QUBIT + f"""
            GADGET Prep {{ RX 0 {decorator} T 0 OUTPUT Q 0 }}
            COMPOSE Inner {{ Prep 0 OUTPUT Q 0 }}
            COMPOSE Outer {{ Inner 0 OUTPUT Q 0 }}
            ACTION {{ RX 0 OUTPUT Q 0 }}
        """)


def test_plain_composition_can_contain_non_clifford_children():
    _build("""
        CODE Q [[1,1]] { LOGICAL X0 Z0 }
        GADGET Prep {
            RX 0 T 0 OUTPUT Q 0
            PROPAGATE OUT0.LX0 FROM
            PROPAGATE OUT0.LZ0 FROM
        }
        COMPOSE Factory { Prep 0 OUTPUT Q 0 }
        GADGET Rotate {
            RX 0 1 R_ZZ(0.125) 0 1 MPP X0*X1 READOUT M0
        }
    """)


def test_postselected_preparation_end_to_end(tmp_path, capsys):
    from deq.cli.simulate import simulate__ler

    path = tmp_path / "postselected.deq"
    path.write_text(QUBIT + """
        GADGET Prep { RX 0 M 0 PRESELECT M0 1 OUTPUT Q 0 }
        ACTION { R 0 X 0 OUTPUT Q 0 }
        GADGET Measure { INPUT Q 0 M 0 READOUT M0 }
        ACTION { INPUT Q 0 M 0 }
        PROGRAM Run { Prep 0 Measure 0 ASSERT_EQ rec[-1] 1 }
    """)
    simulate__ler(
        str(path),
        program="Run",
        shots=16,
        batch_size=16,
        errors=1,
        jobs=1,
        seed=5,
        simulator="qdk",
        loss_model="none",
    )
    output = capsys.readouterr().out
    assert "Logical errors: 0" in output
    assert "Failed shots:   0" in output
    assert "Shots:          16" in output


def test_zero_logical_qubit_code():
    _build("""
        CODE State [[1,0]] { STABILIZER Z0 }
        GADGET Prepare { R 0 OUTPUT State 0 } ACTION { OUTPUT State }
        GADGET Idle { INPUT State 0 OUTPUT State 0 }
        ACTION { INPUT State OUTPUT State }
    """)


@pytest.mark.parametrize("seed", range(20))
def test_clifford_circuits_with_physical_pauli_byproducts(seed):
    import random

    random_source = random.Random(seed)
    circuit = "\n".join(
        random_source.choice(
            ["H 0", "S 1", "CX 0 1", "CX 1 0", "SQRT_X 1", "ISWAP 0 1"]
        )
        for _ in range(12)
    )
    _build(QUBIT + f"""
        GADGET G {{
            INPUT Q 0 INPUT Q 1
            {circuit}
            Y 0 X 1
            OUTPUT Q 0 OUTPUT Q 1
        }} ACTION {{
            INPUT Q 0 INPUT Q 1
            {circuit}
            OUTPUT Q 0 OUTPUT Q 1
        }}
    """)


def test_joint_measure_and_reset_differs_from_joint_measurement():
    source = QUBIT + """
        GADGET G { INPUT Q 0 INPUT Q 1 MZZ 0 1 READOUT M0 OUTPUT Q 0 OUTPUT Q 1 }
        ACTION { INPUT Q 0 INPUT Q 1 MZZ 0 1 CX rec[-1] 1 OUTPUT Q 0 OUTPUT Q 1 }
    """
    gadget = _build(source).gadget_types[0].base
    assert _entries(gadget.physical_correction) == {(3, 0)}


def test_invalid_action_record_reference_is_reported():
    with pytest.raises(ValueError, match="ACTION.*no preceding outcome"):
        _build(QUBIT + """
            GADGET G { INPUT Q 0 OUTPUT Q 0 }
            ACTION { INPUT Q 0 CX rec[-1] 0 OUTPUT Q 0 }
        """)


def test_readout_sign_is_synthesized():
    source = QUBIT + """
        GADGET Measure { INPUT Q 0 M 0 READOUT M0 }
        ACTION { INPUT Q 0 M !0 }
    """
    library = _build(source)
    assert _entries(library.gadget_types[0].base.readout_propagation) == {
        (0, 1),
        (0, 2),
    }
    annotated = annotate(parse(source), loss_model=NoLossModel())
    assert (
        _build(annotated).gadget_types[0].base.readout_propagation
        == library.gadget_types[0].base.readout_propagation
    )


def test_simulation_view_must_also_satisfy_action():
    with pytest.raises(ValueError, match="ACTION"):
        _build(QUBIT + """
            GADGET G { INPUT Q 0 @SIMULATE_ONLY H 0 OUTPUT Q 0 }
            ACTION { INPUT Q 0 OUTPUT Q 0 }
        """)


def test_output_code_is_audited_even_with_manual_checks_disabled():
    with pytest.raises(ValueError, match="ACTION"):
        _build("""
            CODE C [[2,1]] { LOGICAL X0 Z0 STABILIZER Z1 }
            @CHECKS("manual", verify=0)
            GADGET G { R 0 RX 1 OUTPUT C 0 1 CHECK OUT0.S0 }
            ACTION { R 0 OUTPUT C 0 }
        """)


def test_repropagate_has_action_migration_error():
    with pytest.raises(ValueError, match="@REPROPAGATE was removed.*ACTION"):
        _build(QUBIT + """
            GADGET G { INPUT Q 0 OUTPUT Q 0 }
            ACTION { INPUT Q 0 OUTPUT Q 0 }
            @REPROPAGATE COMPOSE C { INPUT Q 0 G 0 OUTPUT Q 0 }
        """)


def test_program_only_build_defers_action_checks():
    from deq.transpiler.jit_library_builder import build_jit_program

    source = QUBIT + """
            GADGET G { INPUT Q 0 H 0 OUTPUT Q 0 }
            ACTION { INPUT Q 0 OUTPUT Q 0 }
        """
    library = build_jit_program(parse(source))
    assert not library.gadget_types[0].base.correction_propagation.i
    with pytest.raises(ValueError, match="ACTION"):
        _build(source)


@pytest.mark.parametrize("simulator", ["static", "qdk"])
@pytest.mark.parametrize(
    "preparation,measurement",
    [
        ("R 0 X 0", "M 0"),
        ("RX 0 Z 0", "MX 0"),
    ],
)
def test_negative_preparation_end_to_end(
    tmp_path, capsys, simulator, preparation, measurement
):
    from deq.cli.simulate import simulate__ler

    source = QUBIT + f"""
        GADGET Prep {{ {preparation} OUTPUT Q 0 }}
        ACTION {{ {preparation} OUTPUT Q 0 }}
        GADGET Measure {{ INPUT Q 0 {measurement} READOUT M0 }}
        ACTION {{ INPUT Q 0 {measurement} }}
        COMPOSE Wrapped {{ Prep 0 OUTPUT Q 0 }}
        PROGRAM Run {{ Wrapped 0 Measure 0 ASSERT_EQ rec[-1] 1 }}
    """
    path = tmp_path / "signed.deq"
    path.write_text(source)
    simulate__ler(
        str(path),
        program="Run",
        shots=16,
        batch_size=16,
        errors=1,
        jobs=1,
        seed=5,
        simulator=simulator,
        loss_model="none",
    )
    output = capsys.readouterr().out
    assert "Logical errors: 0" in output
    assert "Failed shots:   0" in output
    assert "Shots:          16" in output


@pytest.mark.parametrize(
    "filename,program",
    [
        ("compose-repropagate/02_teleport_action.deq", "Simulation"),
        ("conditional-correction/01_teleport_action.deq", "TeleportActionMemoryZ"),
        ("floquet/floquet.deq", "ThreeRoundAction"),
        ("floquet/floquet.deq", "SixRoundIdentity"),
        (
            "floquet/floquet.deq",
            """
        PrepareBlue 0
        VIRTUAL X0*X1 0
        Syndrome 0
        MeasureBlue 0
        ASSERT_EQ rec[-1] 1
        ASSERT_EQ rec[-2] 1
    """,
        ),
        (
            "lattice-surgery/00_lattice_surgery_library.deq",
            """
        PrepareZ 0
        PrepareZ 1
        VIRTUAL X0 1
        ComposeMZZ 0 1
        MeasureZ 0
        MeasureZ 1
        ASSERT_EQ rec[-3] 1
        ASSERT_EQ rec[-2] 0
        ASSERT_EQ rec[-1] 1
    """,
        ),
    ],
)
def test_encoded_actions_end_to_end(tmp_path, capsys, filename, program):
    from deq.cli.simulate import simulate__ler

    original = Path(__file__).parents[2] / "documents/tutorial/examples" / filename
    source = f'IMPORT "{original.as_posix()}"\nPROGRAM Verify {{ {program} }}'
    path = tmp_path / "encoded.deq"
    path.write_text(source)
    simulate__ler(
        str(path),
        program="Verify",
        shots=16,
        batch_size=16,
        errors=1,
        jobs=1,
        seed=5,
        simulator="qdk",
        loss_model="none",
        mako=["p=0"],
    )
    output = capsys.readouterr().out
    assert "Logical errors: 0" in output
    assert "Failed shots:   0" in output
    assert "Shots:          16" in output
