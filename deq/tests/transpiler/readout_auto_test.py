"""Inference preserves authored parities and the full joint readout channel."""

import pytest

from deq.circuit.parser import parse
from deq.cli.strip_tags import strip_jit_library
from deq.transpiler.jit_annotate import annotate
from deq.transpiler.jit_library_builder import build_jit_library, build_jit_program
from deq.transpiler.loss.model_none import NoLossModel

QUBIT = "CODE Q [[1,1]] { LOGICAL X0 Z0 }\n"


def _build(source):
    return build_jit_library(parse(source), loss_model=NoLossModel())


def _entries(matrix):
    return set(zip(matrix.i, matrix.j))


@pytest.mark.parametrize(
    "physical,expected", [("M 0", "READOUT M0 FLIP"), ("M !0", "READOUT M0")]
)
def test_action_readout_sign_is_executable_in_annotation(physical, expected):
    source = QUBIT + f"""
        GADGET G {{ INPUT Q 0 {physical} READOUT M0 }}
        ACTION {{ INPUT Q 0 M !0 }}
    """
    rendered = annotate(parse(source), loss_model=NoLossModel())
    line = next(
        line.strip().split("#")[0].strip()
        for line in rendered.splitlines()
        if line.strip().startswith("READOUT")
    )
    assert line == expected
    assert (
        strip_jit_library(_build(source))[0] == strip_jit_library(_build(rendered))[0]
    )


@pytest.mark.parametrize("inverted", [False, True])
def test_infer_encoded_measurement(inverted):
    source = f"""
        CODE Rep [[3,1]] {{ LOGICAL X0*X1*X2 Z0 STABILIZER Z0*Z1 Z1*Z2 }}
        GADGET G {{ INPUT Rep 0 1 2 MX 0 1 2 READOUT AUTO }}
        ACTION {{ INPUT Rep 0 MX {'!' if inverted else ''}0 }}
    """
    library = _build(source)
    gadget = library.gadget_types[0].base
    assert list(gadget.readouts[0].measurement_indices) == [0, 1, 2]
    assert (0, 0) in _entries(gadget.readout_propagation)
    assert (
        (0, gadget.readout_propagation.cols - 1) in _entries(gadget.readout_propagation)
    ) == inverted
    rendered = annotate(parse(source), loss_model=NoLossModel())
    assert "READOUT AUTO" not in rendered
    assert "READOUT M0 M1 M2" in rendered
    assert strip_jit_library(library)[0] == strip_jit_library(_build(rendered))[0]


@pytest.mark.parametrize(
    "readouts", ["READOUT M0 READOUT AUTO", "READOUT AUTO READOUT M0"]
)
def test_mixed_explicit_and_auto_independent_random_bits(readouts):
    source = f"""
        GADGET G {{ RX 0 1 M 0 1 {readouts} }}
        ACTION {{ RX 0 1 M 0 1 }}
    """
    gadget = _build(source).gadget_types[0].base
    masks = [set(readout.measurement_indices) for readout in gadget.readouts]
    explicit = 0 if readouts.startswith("READOUT M0") else 1
    assert masks[explicit] == {0}
    assert masks[1 - explicit] and masks[1 - explicit] != {0}


def test_infer_correlated_readouts():
    source = """
        GADGET G { RX 0 M 0 READOUT AUTO READOUT AUTO }
        ACTION { RX 6 M 6 M 6 }
    """
    gadget = _build(source).gadget_types[0].base
    assert [list(readout.measurement_indices) for readout in gadget.readouts] == [
        [0],
        [0],
    ]


def test_infer_three_readouts_with_one_correlation():
    gadget = _build("""
        GADGET G { RX 0 1 M 0 1 READOUT AUTO READOUT AUTO READOUT AUTO }
        ACTION { R 6 MX 6 M 6 M 6 }
    """).gadget_types[0].base
    masks = [set(readout.measurement_indices) for readout in gadget.readouts]
    assert masks[0] and masks[1] and masks[0] != masks[1] and masks[1] == masks[2]


@pytest.mark.parametrize("body", ["MPAD 0", "RX 0 M 0"])
def test_cannot_invent_missing_independent_randomness(body):
    with pytest.raises(ValueError, match="ACTION"):
        _build(f"""
            GADGET G {{ {body} READOUT AUTO READOUT AUTO }}
            ACTION {{ RX 0 1 M 0 1 }}
        """)


def test_random_readout_cannot_leak_discarded_logical_data():
    source = QUBIT + """
        GADGET G { INPUT Q 0 M 0 RX 1 M 1 READOUT AUTO }
        ACTION { INPUT Q 0 RX 1 M 1 }
    """
    gadget = _build(source).gadget_types[0].base
    assert list(gadget.readouts[0].measurement_indices) == [1]
    without_auxiliary = source.replace("M 0 RX 1 M 1 READOUT", "M 0 READOUT")
    with pytest.raises(ValueError, match="ACTION.*READOUT AUTO"):
        _build(without_auxiliary)


def test_infer_joint_quantum_and_classical_correlation():
    library = _build(QUBIT + """
        GADGET G { R 0 RX 1 M 1 READOUT AUTO OUTPUT Q 0 }
        ACTION { RX 0 M 0 OUTPUT Q 0 }
    """)
    gadget = library.gadget_types[0].base
    assert list(gadget.readouts[0].measurement_indices) == [0]
    assert (1, 0) in _entries(gadget.physical_correction)


def test_inference_respects_pinned_readout_corrections():
    gadget = _build(QUBIT + """
        GADGET G {
            INPUT Q 0 RX 1 2 M 1 2 READOUT AUTO OUTPUT Q 0
            PROPAGATE OUT0.LZ0 FROM IN0.LZ0 M1 R0
        } ACTION { INPUT Q 0 RX 1 M 1 OUTPUT Q 0 }
    """).gadget_types[0].base
    assert list(gadget.readouts[0].measurement_indices) == [1]


def test_explicit_wrong_measurement_is_not_rewritten():
    with pytest.raises(ValueError, match="ACTION"):
        _build(QUBIT + """
            GADGET G { INPUT Q 0 RX 1 M 1 M 0 READOUT M0 }
            ACTION { INPUT Q 0 M 0 }
        """)


@pytest.mark.parametrize("value", [0, 1])
def test_inferred_constants_have_explicit_annotation(value):
    source = f"GADGET G {{ READOUT AUTO }} ACTION {{ MPAD {value} }}"
    rendered = annotate(parse(source), loss_model=NoLossModel())
    assert ("READOUT _ FLIP" if value else "READOUT _") in rendered
    assert "AUTO" not in rendered
    assert (
        strip_jit_library(_build(source))[0] == strip_jit_library(_build(rendered))[0]
    )


@pytest.mark.parametrize(
    "builder", [_build, lambda source: build_jit_program(parse(source))]
)
def test_auto_requires_action(builder):
    with pytest.raises(ValueError, match="READOUT AUTO.*requires.*ACTION"):
        builder("GADGET G { R 0 M 0 READOUT AUTO }")


def test_missing_readout_does_not_create_outputs():
    with pytest.raises(ValueError, match="READOUTs, got 0"):
        _build("GADGET G { RX 0 M 0 } ACTION { RX 0 M 0 }")


def test_non_clifford_auto_reports_unsupported_verification():
    with pytest.raises(ValueError, match="READOUT AUTO.*Clifford"):
        _build("GADGET G { RX 0 T 0 M 0 READOUT AUTO } ACTION { RX 0 T 0 M 0 }")


@pytest.mark.parametrize(
    "text", ["READOUT", "READOUT AUTO FLIP", "READOUT AUTO M0", "READOUT _ M0"]
)
def test_invalid_readout_syntax_is_rejected(text):
    with pytest.raises((SyntaxError, ValueError)):
        _build(f"GADGET G {{ R 0 M 0 {text} }} ACTION {{ M 0 }}")


def test_auto_readout_respects_postselection():
    source = """
        GADGET G { RX 0 M 0 PRESELECT M0 1 READOUT AUTO }
        ACTION { MPAD 1 }
    """
    rendered = annotate(parse(source), loss_model=NoLossModel())
    assert "READOUT _ FLIP" in rendered
    assert (
        strip_jit_library(_build(source))[0] == strip_jit_library(_build(rendered))[0]
    )


def test_randomness_completion_matches_exhaustive_small_matrices():
    from itertools import product
    from binar import BitMatrix, rank
    from deq.transpiler.actions.validation import _complete_measurement_rank

    matrices = [
        BitMatrix([bits[:2], bits[2:]]) for bits in product([False, True], repeat=4)
    ]
    for masks in matrices:
        for variations in matrices:
            chosen = _complete_measurement_rank(masks, variations)
            expected = max(
                rank(masks ^ (variations @ candidate)) for candidate in matrices
            )
            assert rank(masks ^ (variations @ chosen)) == expected


@pytest.mark.parametrize(
    "rows,columns,variables", [(0, 0, 0), (0, 3, 2), (3, 0, 2), (2, 3, 0)]
)
def test_randomness_completion_handles_empty_dimensions(rows, columns, variables):
    from binar import BitMatrix
    from deq.transpiler.actions.validation import _complete_measurement_rank

    result = _complete_measurement_rank(
        BitMatrix.zeros(rows, columns), BitMatrix.zeros(rows, variables)
    )
    assert result.shape == (variables, columns)


@pytest.mark.parametrize("seed", range(12))
def test_infer_readouts_of_seeded_clifford_instruments(seed):
    import random

    generator = random.Random(seed)
    instructions = "\n".join(
        generator.choice(["H 0", "S 1", "CX 0 1", "MX 1", "M 0", "RX 1"])
        for _ in range(12)
    )
    count = sum(line.startswith(("MX ", "M ")) for line in instructions.splitlines())
    declarations = " ".join("READOUT AUTO" for _ in range(count))
    source = f"""
        CODE Q2 [[2,2]] {{ LOGICAL X0 Z0 LOGICAL X1 Z1 }}
        GADGET G {{ INPUT Q2 0 1 {instructions} {declarations} OUTPUT Q2 0 1 }}
        ACTION {{ INPUT Q2 0 1 {instructions} OUTPUT Q2 0 1 }}
    """
    library = _build(source)
    assert library == _build(source)
    rendered = annotate(parse(source), loss_model=NoLossModel())
    assert "AUTO" not in rendered
    assert strip_jit_library(library)[0] == strip_jit_library(_build(rendered))[0]


def test_composition_preserves_inferred_child_readouts():
    source = """
        GADGET Pair { RX 6 M 6 READOUT AUTO READOUT AUTO }
        ACTION { RX 6 M 6 M 6 }
        COMPOSE Inner { Pair }
        COMPOSE Outer { Inner Inner }
        ACTION { REPEAT 2 { RX 6 M 6 M 6 } }
    """
    library = _build(source)
    outer = next(g for g in library.gadget_types if g.base.name == "Outer")
    assert [list(readout.measurement_indices) for readout in outer.base.readouts] == [
        [0],
        [0],
        [1],
        [1],
    ]
    rendered = annotate(parse(source), loss_model=NoLossModel())
    assert (
        strip_jit_library(_build(source))[0] == strip_jit_library(_build(rendered))[0]
    )


def test_inference_precedes_noise_and_loss_projection():
    source = QUBIT + """
        GADGET G {
            INPUT Q 0 X_ERROR(0.1) 0 LOSS_ERROR(0.1) 0 M 0 READOUT AUTO
        } ACTION { INPUT Q 0 M 0 }
    """
    document = parse(source)
    library = build_jit_library(document)
    explicit = build_jit_library(parse(source.replace("READOUT AUTO", "READOUT M0")))
    assert strip_jit_library(library)[0] == strip_jit_library(explicit)[0]
    rendered = annotate(document)
    assert (
        strip_jit_library(library)[0]
        == strip_jit_library(build_jit_library(parse(rendered)))[0]
    )


@pytest.mark.parametrize(
    "arguments",
    [
        {"targets": [object()]},
        {"flip": True},
    ],
)
def test_python_auto_cannot_mix_explicit_terms(arguments):
    from deqagram import ReadoutStatement, GadgetDefinition, DeqFile

    with pytest.raises(ValueError, match="READOUT AUTO cannot include"):
        build_jit_library(
            DeqFile(
                definitions=[
                    GadgetDefinition(
                        name="Invalid",
                        body=[ReadoutStatement(auto=True, **arguments)],
                        action=[],
                    ),
                ]
            )
        )


def test_inferred_inverted_encoded_readout_end_to_end(tmp_path, capsys):
    from deq.cli.simulate import simulate__ler

    source = """
        CODE Rep [[3,1]] { LOGICAL X0*X1*X2 Z0 STABILIZER Z0*Z1 Z1*Z2 }
        GADGET Prep { R 0 1 2 H 0 CX 0 1 0 2 OUTPUT Rep 0 1 2 }
        ACTION { RX 0 OUTPUT Rep 0 }
        GADGET Measure { INPUT Rep 0 1 2 MX 0 1 2 READOUT AUTO }
        ACTION { INPUT Rep 0 MX !0 }
        PROGRAM Run { Prep 0 Measure 0 ASSERT_EQ rec[-1] 1 }
    """
    path = tmp_path / "inferred.deq"
    path.write_text(annotate(parse(source), loss_model=NoLossModel()))
    simulate__ler(
        str(path),
        program="Run",
        shots=32,
        batch_size=32,
        errors=1,
        jobs=1,
        seed=7,
        simulator="qdk",
        loss_model="none",
    )
    report = capsys.readouterr().out
    assert "Logical errors: 0" in report
    assert "Failed shots:   0" in report
    assert "Shots:          32" in report
