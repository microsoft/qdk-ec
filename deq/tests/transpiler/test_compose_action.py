"""Composite logical contracts preserve readout interfaces and merged checks."""

import pytest

from deq.cli.strip_tags import strip_jit_library
from deqagram import (
    CodeDefinition,
    ComposeDefinition,
    GadgetDefinition,
    Instruction,
    MeasurementRecordTarget,
    PhysicalMeasurementTarget,
    QubitTarget,
    ReadoutStatement,
)
from deq.circuit.parser import parse
from deq.transpiler.compose_builder import (
    bind_composed_readouts,
    compose_to_synthetic_gadget,
)
from deq.transpiler.jit_library_builder import build_jit_library, build_jit_program

_TELEPORTATION_SOURCE = """
CODE Code[[4,1,2]] {
    LOGICAL X0*X2 Z0*Z1
    STABILIZER Z0*Z2 Z1*Z3 X0*X1*X2*X3
}

GADGET PrepareZero {
    R 0 1 2 3
    MPP X0*X1*X2*X3
    OUTPUT Code 0 1 2 3
}

GADGET CNOT {
    INPUT Code 0 1 2 3
    INPUT Code 4 5 6 7
    CX 0 4 1 5 2 6 3 7
    OUTPUT Code 0 1 2 3
    OUTPUT Code 4 5 6 7
}

GADGET MeasureX {
    INPUT Code 0 1 2 3
    MX 0 1 2 3
    READOUT M0 M2
}
"""


_TELEPORT_ACTION = """
ACTION {
    INPUT Code 0
    RX 1
    M 1
    OUTPUT Code 0
}
"""


class TestComposeActionPresence:
    def test_present(self) -> None:
        src = _TELEPORTATION_SOURCE + """
            COMPOSE C {
                INPUT Code 0
                PrepareZero 1
                CNOT 0 1
                MeasureX 0
                OUTPUT Code 1
            }
            """ + _TELEPORT_ACTION
        compose = next(
            d
            for d in parse(src).definitions
            if d.__class__.__name__ == "ComposeDefinition"
        )
        assert compose.action is not None

    def test_absent(self) -> None:
        src = _TELEPORTATION_SOURCE + """
            COMPOSE C {
                INPUT Code 0
                PrepareZero 1
                CNOT 0 1
                MeasureX 0
                OUTPUT Code 1
            }
            """
        compose = next(
            d
            for d in parse(src).definitions
            if d.__class__.__name__ == "ComposeDefinition"
        )
        assert compose.action is None


class TestRepropagateWithAction:
    @pytest.mark.parametrize("builder", [build_jit_library, build_jit_program])
    def test_combination_is_rejected(self, builder) -> None:
        src = _TELEPORTATION_SOURCE + """
            @REPROPAGATE
            COMPOSE C {
                INPUT Code 0
                PrepareZero 1
                CNOT 0 1
                MeasureX 0
                OUTPUT Code 1
            }
            """ + _TELEPORT_ACTION
        with pytest.raises(
            ValueError, match="COMPOSE 'C': @REPROPAGATE cannot be combined with ACTION"
        ):
            builder(parse(src))


    @pytest.mark.parametrize("builder", [build_jit_library, build_jit_program])
    @pytest.mark.parametrize(
        "children,inlined",
        [
            ("", "GADGET 'Bit'"),
            ("COMPOSE Inner { Bit }", "GADGET 'Bit'"),
            ("COMPOSE Inner { Plain } ACTION { RX 0 M 0 }", "COMPOSE 'Inner'"),
        ],
    )
    def test_descendant_actions_are_rejected(self, builder, children, inlined) -> None:
        child = "Inner" if children else "Bit"
        source = f"""
            GADGET Bit {{ RX 0 M 0 READOUT AUTO }} ACTION {{ RX 0 M 0 }}
            GADGET Plain {{ RX 0 M 0 READOUT M0 }}
            {children}
            @REPROPAGATE COMPOSE C {{ {child} }}
        """
        with pytest.raises(
            ValueError,
            match=f"COMPOSE 'C': @REPROPAGATE cannot inline {inlined}, which declares "
            "ACTION.*replace @REPROPAGATE with an ACTION",
        ):
            builder(parse(source))


class TestComposeActionBuildPath:

    def test_teleportation_compose_builds(self) -> None:
        src = _TELEPORTATION_SOURCE + """
            COMPOSE Teleport {
                INPUT Code 0
                PrepareZero 1
                CNOT 0 1
                MeasureX 0
                OUTPUT Code 1
            }
            """ + _TELEPORT_ACTION
        lib = build_jit_library(parse(src))
        names = {g.base.name for g in lib.gadget_types}
        assert "Teleport" in names

    def test_action_compose_matches_handwritten_flat_gadget(self) -> None:
        """The COMPOSE ACTION produces the same JitGadgetType (after
        tag stripping and gtype normalization) as a hand-written flat GADGET
        with the same inlined body."""
        compose_src = _TELEPORTATION_SOURCE + """
            COMPOSE Teleport {
                INPUT Code 0
                PrepareZero 1
                CNOT 0 1
                MeasureX 0
                OUTPUT Code 1
            }
            """ + _TELEPORT_ACTION
        # Hand-written equivalent: same circuit, written as a flat GADGET.
        # The body was derived by tracing the COMPOSE inlining by hand:
        # qubit 0 = input wire 0 (4 qubits dense: 0..3),
        # qubit 1 = wire 1 (4 qubits: 4..7).
        flat_src = _TELEPORTATION_SOURCE + """
            GADGET Teleport {
                INPUT Code 0 1 2 3
                R 4 5 6 7
                MPP X4*X5*X6*X7
                CX 0 4 1 5 2 6 3 7
                MX 0 1 2 3
                READOUT M1 M3
                OUTPUT Code 4 5 6 7
            }
            """ + _TELEPORT_ACTION
        lib_compose = build_jit_library(parse(compose_src))
        lib_flat = build_jit_library(parse(flat_src))

        compose_gt = next(
            g for g in lib_compose.gadget_types if g.base.name == "Teleport"
        )
        flat_gt = next(g for g in lib_flat.gadget_types if g.base.name == "Teleport")

        # Compare structural fields (gtype is allowed to differ since
        # the two libraries are independent).
        assert compose_gt.base.measurements == flat_gt.base.measurements
        assert list(compose_gt.base.inputs) == list(flat_gt.base.inputs)
        assert list(compose_gt.base.outputs) == list(flat_gt.base.outputs)
        assert list(compose_gt.base.readouts) == list(flat_gt.base.readouts)
        assert (
            compose_gt.base.correction_propagation
            == flat_gt.base.correction_propagation
        )
        assert compose_gt.base.physical_correction == flat_gt.base.physical_correction
        assert list(compose_gt.finished_checks) == list(flat_gt.finished_checks)
        assert list(compose_gt.unfinished_checks) == list(flat_gt.unfinished_checks)


class TestComposeToSyntheticGadget:
    def test_synthetic_gadget_has_compose_name_and_no_decorators(self) -> None:
        src = _TELEPORTATION_SOURCE + """
            @GTYPE(7)
            COMPOSE T {
                INPUT Code 0
                PrepareZero 1
                CNOT 0 1
                MeasureX 0
                OUTPUT Code 1
            }
            """ + _TELEPORT_ACTION
        qfile = parse(src)
        from deqagram import (
            CodeDefinition,
            ComposeDefinition,
            GadgetDefinition,
        )

        codes = {d.name: d for d in qfile.definitions if isinstance(d, CodeDefinition)}
        gadgets = {
            d.name: d for d in qfile.definitions if isinstance(d, GadgetDefinition)
        }
        composes = {
            d.name: d for d in qfile.definitions if isinstance(d, ComposeDefinition)
        }
        synthetic = compose_to_synthetic_gadget(composes["T"], gadgets, {}, codes)
        assert synthetic.name == "T"
        assert synthetic.decorators == []
        assert synthetic.input_ports
        assert synthetic.output_ports
        assert synthetic.action == composes["T"].action


class TestActionPreservesMergeChecks:
    """``ACTION`` recomputes propagation matrices and ERRORs from
    the inlined circuit, but the *check structure* (which measurements
    each finished/unfinished check XORs together, the parities, the
    finished/unfinished split) must match what the normal
    ``merge()``-based COMPOSE pipeline produces.  Otherwise users
    relying on a specific check basis from their sub-gadgets would see
    it silently change as soon as they add ``ACTION``.
    """

    @staticmethod
    def _strip_check_tag(check):
        out = type(check)()
        out.CopyFrom(check)
        out.base.tag = ""
        return out

    @classmethod
    def _checks_equal(cls, a, b) -> bool:
        return [cls._strip_check_tag(c).SerializeToString() for c in a] == [
            cls._strip_check_tag(c).SerializeToString() for c in b
        ]

    def _assert_checks_match(
        self, base: str, compose_body: str, name: str, action: str
    ) -> None:
        lib_merge = build_jit_library(parse(base + compose_body))
        lib_repro = build_jit_library(parse(base + compose_body + action))
        gt_merge = next(g for g in lib_merge.gadget_types if g.base.name == name)
        gt_repro = next(g for g in lib_repro.gadget_types if g.base.name == name)

        assert len(gt_merge.finished_checks) == len(gt_repro.finished_checks)
        assert len(gt_merge.unfinished_checks) == len(gt_repro.unfinished_checks)
        assert self._checks_equal(gt_merge.finished_checks, gt_repro.finished_checks)
        assert self._checks_equal(
            gt_merge.unfinished_checks, gt_repro.unfinished_checks
        )

    def test_teleportation_checks_match(self) -> None:
        compose = (
            "COMPOSE Teleport {\n"
            "    INPUT Code 0\n"
            "    PrepareZero 1\n"
            "    CNOT 0 1\n"
            "    MeasureX 0\n"
            "    OUTPUT Code 1\n"
            "}\n"
        )
        self._assert_checks_match(
            _TELEPORTATION_SOURCE, compose, "Teleport", _TELEPORT_ACTION
        )

    def test_simple_cycle_checks_match(self) -> None:
        base = """
        CODE C[[3,1,1]] {
            LOGICAL X0*X1*X2 Z0*Z1*Z2
            STABILIZER Z0*Z1 Z1*Z2
        }
        GADGET Idle {
            INPUT C 0 1 2
            OUTPUT C 0 1 2
        }
        GADGET Syndrome {
            INPUT C 0 1 2
            R 3 4
            CX 0 3 1 3 1 4 2 4
            M 3 4
            OUTPUT C 0 1 2
        }
        """
        compose = (
            "COMPOSE Cycle {\n"
            "    INPUT C 0\n"
            "    Idle 0\n"
            "    Syndrome 0\n"
            "    Idle 0\n"
            "    OUTPUT C 0\n"
            "}\n"
        )
        self._assert_checks_match(
            base, compose, "Cycle", "ACTION { INPUT C 0 OUTPUT C 0 }"
        )

    def test_repeated_syndrome_rounds_preserve_round_to_round_checks(self) -> None:
        """Multi-round syndrome extraction (the FTPrepareZ / repetition-code
        memory case from the user's repro): merge() derives weight-2
        round-to-round comparisons, while the auto plugin on the flat
        circuit derives weight-1 single-measurement checks.

        ACTION must preserve the merge-derived weight-2 structure
        — otherwise users who add ACTION silently lose the
        round-to-round comparison checks that decoders rely on.
        """
        base = """
        CODE C[[3,1,1]] {
            LOGICAL X0*X1*X2 Z0
            STABILIZER Z0*Z1 Z1*Z2
        }
        GADGET PrepareZ {
            R 0 1 2
            OUTPUT C 0 1 2
        }
        GADGET Syndrome {
            INPUT C 0 2 4
            R 1 3
            CX 0 1 2 3
            CX 2 1 4 3
            M 1 3
            OUTPUT C 0 2 4
        }
        """
        compose = (
            "COMPOSE FTPrepareZ {\n"
            "    PrepareZ 0\n"
            "    REPEAT 3 { Syndrome 0 }\n"
            "    OUTPUT C 0\n"
            "}\n"
        )
        # First check the property the test is meant to lock in: merge()
        # produces the round-to-round structure.  This guards against a
        # regression in the merge() path itself silently making this
        # test trivially pass.
        lib_merge = build_jit_library(parse(base + compose))
        gt_merge = next(
            g for g in lib_merge.gadget_types if g.base.name == "FTPrepareZ"
        )
        merge_finished_weights = sorted(
            len(c.measurements) for c in gt_merge.finished_checks
        )
        assert merge_finished_weights == [1, 1, 2, 2, 2, 2], (
            "regression: merge() pipeline no longer produces round-to-round "
            f"checks; got weights {merge_finished_weights!r}"
        )

        self._assert_checks_match(
            base, compose, "FTPrepareZ", "ACTION { R 0 OUTPUT C 0 }"
        )


class TestComposeActionAnnotateRoundtrip:
    """``deq annotate`` retains composite contracts and all readouts."""

    def test_annotate_then_retranspile_byte_equivalent(self) -> None:
        from deq.transpiler.jit_annotate import annotate as render_annotated

        src = _TELEPORTATION_SOURCE + """
            COMPOSE Teleport {
                INPUT Code 0
                PrepareZero 1
                CNOT 0 1
                MeasureX 0
                OUTPUT Code 1
            }
            """ + _TELEPORT_ACTION
        qfile = parse(src)
        rendered = render_annotated(qfile)
        # The annotated COMPOSE is rendered as a regular GADGET block.
        assert "GADGET Teleport {" in rendered
        assert "} ACTION {" in rendered
        # Re-transpile and compare (after tag-stripping).
        orig_lib = build_jit_library(qfile)
        anno_lib = build_jit_library(parse(rendered))
        orig_stripped, _ = strip_jit_library(orig_lib)
        anno_stripped, _ = strip_jit_library(anno_lib)
        assert orig_stripped.SerializeToString() == anno_stripped.SerializeToString()


def test_nested_composite_actions_accept_child_actions():
    source = """
        CODE Q [[1,1]] { LOGICAL X0 Z0 }
        GADGET Identity { INPUT Q 0 OUTPUT Q 0 }
        ACTION { INPUT Q 0 OUTPUT Q 0 }
        COMPOSE Inner { INPUT Q 0 Identity 0 OUTPUT Q 0 }
        ACTION { INPUT Q 0 OUTPUT Q 0 }
        COMPOSE Outer { INPUT Q 0 REPEAT 2 { Inner 0 } OUTPUT Q 0 }
        ACTION { INPUT Q 0 OUTPUT Q 0 }
    """
    library = build_jit_library(parse(source))
    for gadget in library.gadget_types:
        matrix = gadget.base.correction_propagation
        assert set(zip(matrix.i, matrix.j)) == {(0, 0), (1, 1)}


_CORRELATED_READOUTS = """
GADGET Zero { MPAD 0 READOUT M0 } ACTION { MPAD 0 }
GADGET Pair { RX 6 M 6 READOUT M0 READOUT M0 }
ACTION { RX 6 M 6 M 6 }
COMPOSE Readouts { Zero Pair Zero }
"""


def test_action_preserves_readout_count_order_and_correlations():
    source = _CORRELATED_READOUTS + "ACTION { MPAD 0 RX 6 M 6 M 6 MPAD 0 }"
    gadget = next(
        item
        for item in build_jit_library(parse(source)).gadget_types
        if item.base.name == "Readouts"
    )
    assert [list(readout.measurement_indices) for readout in gadget.base.readouts] == [
        [0],
        [1],
        [1],
        [2],
    ]


@pytest.mark.parametrize(
    "action",
    [
        "ACTION {}",
        "ACTION { MPAD 0 R 6 MX 6 R 6 MX 6 MPAD 0 }",
        "ACTION { RX 6 M 6 M 6 MPAD 0 0 }",
    ],
)
def test_wrong_composite_readout_contract_is_rejected(action):
    with pytest.raises(ValueError, match="ACTION"):
        build_jit_library(parse(_CORRELATED_READOUTS + action))


def test_correlated_readouts_annotate_roundtrip():
    from deq.transpiler.jit_annotate import annotate

    document = parse(_CORRELATED_READOUTS + "ACTION { MPAD 0 RX 6 M 6 M 6 MPAD 0 }")
    rendered = annotate(document)
    original, _ = strip_jit_library(build_jit_library(document))
    restored, _ = strip_jit_library(build_jit_library(parse(rendered)))
    assert restored == original


def test_parent_action_rechooses_frames_at_its_boundary():
    document = parse("""
        CODE Q [[1,1]] { LOGICAL X0 Z0 }
        GADGET Flip { INPUT Q 0 OUTPUT Q 0 }
        ACTION { INPUT Q 0 X 0 OUTPUT Q 0 }
        COMPOSE Inherited { INPUT Q 0 Flip 0 OUTPUT Q 0 }
        COMPOSE Identity { INPUT Q 0 Flip 0 OUTPUT Q 0 }
        ACTION { INPUT Q 0 OUTPUT Q 0 }
    """)
    gadgets = {g.base.name: g.base for g in build_jit_library(document).gadget_types}
    for name in ("Flip", "Inherited"):
        matrix = gadgets[name].correction_propagation
        assert set(zip(matrix.i, matrix.j)) == {(0, 0), (1, 1), (1, 2)}
    matrix = gadgets["Identity"].correction_propagation
    assert set(zip(matrix.i, matrix.j)) == {(0, 0), (1, 1)}


def test_parent_action_does_not_skip_child_contract_validation():
    with pytest.raises(ValueError, match="Wrong.*ACTION"):
        build_jit_library(parse("""
            CODE Q [[1,1]] { LOGICAL X0 Z0 }
            GADGET Wrong { INPUT Q 0 H 0 OUTPUT Q 0 }
            ACTION { INPUT Q 0 OUTPUT Q 0 }
            COMPOSE Parent { INPUT Q 0 Wrong 0 OUTPUT Q 0 }
            ACTION { INPUT Q 0 H 0 OUTPUT Q 0 }
        """))


def test_program_only_action_does_not_change_simulator_metadata():
    source = """
        CODE Q [[1,1]] { LOGICAL X0 Z0 }
        @PRIVATE GADGET Idle { INPUT Q 0 OUTPUT Q 0 }
        COMPOSE Wrapper { INPUT Q 0 Idle 0 OUTPUT Q 0 }
    """
    plain = build_jit_program(parse(source))
    contracted = build_jit_program(parse(source + "ACTION { INPUT Q 0 OUTPUT Q 0 }"))
    assert contracted.metadata == plain.metadata
    assert "loss_strategy" not in contracted.metadata.fields


def test_action_does_not_silently_drop_declared_errors():
    from deq.transpiler.jit_annotate import annotate

    source = """
        CODE Q [[1,1]] { LOGICAL X0 Z0 }
        GADGET Abstract {
            INPUT Q 0 OUTPUT Q 0 ERROR(0.1) OUT0.LX0
        }
        COMPOSE Wrapper { INPUT Q 0 Abstract 0 OUTPUT Q 0 }
    """
    ordinary = build_jit_library(parse(source))
    original = next(g for g in ordinary.gadget_types if g.base.name == "Wrapper")
    document = parse(source + "ACTION { INPUT Q 0 X 0 OUTPUT Q 0 }")
    library = build_jit_library(document)
    contracted = next(g for g in library.gadget_types if g.base.name == "Wrapper")
    assert contracted.errors == original.errors
    rebuilt = build_jit_library(parse(annotate(document)))
    assert strip_jit_library(library)[0] == strip_jit_library(rebuilt)[0]


@pytest.mark.parametrize(
    "wrapper",
    [
        "COMPOSE Wrapper { INPUT Q 0 Abstract 0 OUTPUT Q 0 }",
        "COMPOSE Inner { INPUT Q 0 Abstract 0 OUTPUT Q 0 } "
        "COMPOSE Wrapper { INPUT Q 0 Inner 0 OUTPUT Q 0 }",
    ],
)
def test_abstract_errors_cannot_be_reprojected_without_measurement_deltas(wrapper):
    source = f"""
        CODE Q [[1,1]] {{ LOGICAL X0 Z0 }}
        GADGET Abstract {{
            INPUT Q 0 RX 1 M 1 READOUT M0 OUTPUT Q 0
            ERROR(0.1) OUT0.LX0
        }}
        {wrapper}
        ACTION {{ INPUT Q 0 RX 1 M 1 CZ rec[-1] 0 OUTPUT Q 0 }}
    """
    with pytest.raises(
        ValueError, match="'Wrapper' ACTION: sub-GADGET 'Abstract' has declared ERROR or LOSS"
    ):
        build_jit_library(parse(source))


def test_plain_composition_places_noise_errors_of_an_action_child():
    from deq.transpiler.jit_annotate import annotate

    rendered = annotate(parse("""
        CODE Q [[1,1]] { LOGICAL X0 Z0 }
        GADGET Noisy { INPUT Q 0 R 1 X_ERROR(0.1) 0 CX 1 0 M 1 OUTPUT Q 0 }
        COMPOSE Inner { INPUT Q 0 Noisy 0 OUTPUT Q 0 } ACTION { INPUT Q 0 OUTPUT Q 0 }
        COMPOSE Outer { INPUT Q 0 Inner 0 Inner 0 OUTPUT Q 0 }
    """))
    lines = [
        line.strip() for line in rendered[rendered.index("GADGET Outer {"):].splitlines()
    ]
    noise = [index for index, line in enumerate(lines) if line.startswith("X_ERROR")]
    assert len(noise) == 2
    assert all(lines[index + 1].startswith("ERROR(0.1) OUT0.LX0") for index in noise)


def test_declared_loss_model_is_retained_when_frames_do_not_change():
    from deq.transpiler.jit_annotate import annotate

    document = parse("""
        CODE Q [[1,1]] { LOGICAL X0 Z0 }
        GADGET Abstract {
            R 0 OUTPUT Q 0 ERROR(0) OUT0.LX0
            LOSS(0.1) SE0 OUT0.L0
        }
        COMPOSE Wrapper { Abstract 0 OUTPUT Q 0 }
        ACTION { R 0 OUTPUT Q 0 }
    """)
    library = build_jit_library(document)
    contracted = next(g for g in library.gadget_types if g.base.name == "Wrapper")
    assert len(contracted.base.loss_model.losses) == 1
    rebuilt = build_jit_library(parse(annotate(document)))
    assert strip_jit_library(library)[0] == strip_jit_library(rebuilt)[0]


def test_readout_retains_an_earlier_child_frame_correction():
    source = """
        CODE A [[2,1]] { LOGICAL X0*X1 Z0 STABILIZER Z0*Z1 }
        CODE B [[1,1]] { LOGICAL X0 Z0 }
        GADGET Split { INPUT A 0 1 MX 1 OUTPUT B 0 }
        ACTION { INPUT A 0 OUTPUT B 0 }
        GADGET Read { INPUT B 0 MX 0 READOUT M0 }
        ACTION { INPUT B 0 MX 0 }
        COMPOSE Combined { INPUT A 0 Split 0 Read 0 }
        ACTION { INPUT A 0 MX 0 }
    """
    library = build_jit_library(parse(source))
    combined = next(g for g in library.gadget_types if g.base.name == "Combined")
    assert list(combined.base.readouts[0].measurement_indices) == [0, 1]
    synthetic = _synthetic_gadget(source, "Combined")
    source_readout = next(
        statement
        for statement in synthetic.body
        if isinstance(statement, ReadoutStatement)
    )
    assert source_readout.targets == [MeasurementRecordTarget(1)]
    codes = {
        definition.name: definition
        for definition in parse(source).definitions
        if isinstance(definition, CodeDefinition)
    }
    bind_composed_readouts(
        synthetic,
        codes,
        readouts=combined.base.readouts,
        readout_propagation=combined.base.readout_propagation,
    )
    bound_readout = next(
        statement
        for statement in synthetic.body
        if isinstance(statement, ReadoutStatement)
    )
    assert bound_readout.targets == [
        PhysicalMeasurementTarget(0),
        PhysicalMeasurementTarget(1),
    ]
    assert source_readout.targets == [MeasurementRecordTarget(1)]


def test_composite_action_checks_conditional_readout_dependencies():
    source = """
        CODE Q [[1,1]] { LOGICAL X0 Z0 }
        GADGET Coin { RX 0 M 0 READOUT M0 } ACTION { RX 0 M 0 }
        GADGET Measure { INPUT Q 0 M 0 READOUT M0 }
        ACTION { INPUT Q 0 M 0 }
        COMPOSE ControlledRead {
            INPUT Q 0
            Coin
            CONDITIONAL rec[-1] X0 0
            Measure 0
        } ACTION {
            INPUT Q 0
            RX 1
            M 1
            CX rec[-1] 0
            M 0
        }
    """
    library = build_jit_library(parse(source))
    combined = next(g for g in library.gadget_types if g.base.name == "ControlledRead")
    assert [
        list(readout.measurement_indices) for readout in combined.base.readouts
    ] == [
        [0],
        [0, 1],
    ]


def test_padded_measurement_values_are_not_qubit_indices():
    source = """
        CODE Q [[2,2]] { LOGICAL X0 Z0 LOGICAL X1 Z1 }
        GADGET Idle { INPUT Q 0 1 OUTPUT Q 0 1 }
        ACTION { INPUT Q 0 1 OUTPUT Q 0 1 }
        GADGET One { MPAD 1 READOUT M0 } ACTION { MPAD 1 }
        COMPOSE C { INPUT Q 0 Idle 0 One OUTPUT Q 0 }
        ACTION { INPUT Q 0 1 MPAD 1 OUTPUT Q 0 1 }
    """
    synthetic = _synthetic_gadget(source, "C")
    padded = next(
        statement
        for statement in synthetic.body
        if isinstance(statement, Instruction) and statement.name == "MPAD"
    )
    assert padded.targets == [QubitTarget(1)]
    build_jit_library(parse(source))


@pytest.mark.parametrize(
    "before,after",
    [
        ("READOUT M0", ""),
        ("", "READOUT rec[-2]"),
    ],
)
def test_composite_readouts_are_not_shifted_by_virtual_measurements(before, after):
    from deq.transpiler.jit_annotate import annotate

    source = f"""
        CODE Q [[2,1]] {{ LOGICAL X0*X1 Z0 STABILIZER Z0*Z1 }}
        GADGET G {{
            INPUT Q 0 1
            {before}
            MPP Z0*Z1
            OUTPUT Q 0 1
            {after}
        }} ACTION {{ INPUT Q 0 MPAD 0 OUTPUT Q 0 }}
        COMPOSE C {{ INPUT Q 0 G 0 OUTPUT Q 0 }}
        ACTION {{ INPUT Q 0 MPAD 0 OUTPUT Q 0 }}
    """
    document = parse(source)
    original = build_jit_library(document)
    composed = next(g for g in original.gadget_types if g.base.name == "C")
    assert list(composed.base.readouts[0].measurement_indices) == [0]
    restored = build_jit_library(parse(annotate(document)))
    assert strip_jit_library(original)[0] == strip_jit_library(restored)[0]


class TestPreselectPreservedThroughCompose:
    """PRESELECT statements authored on a sub-gadget must survive when the
    gadget is inlined into a COMPOSE.
    """

    _SOURCE = """
CODE Trivial [[1,1,1]] { LOGICAL X0 Z0 }

GADGET PrepA {
    R 0
    H 0
    M 0
    PRESELECT rec[-1]
    OUTPUT Trivial 0
}

GADGET PrepB {
    INPUT Trivial 0
    H 0
    M 0
    PRESELECT rec[-1] 1
    OUTPUT Trivial 0
}

GADGET Measure {
    INPUT Trivial 0
    M 0
    READOUT rec[-1]
}

COMPOSE PrepAB {
    OUTPUT Trivial 0
    PrepA OUT(0)
    PrepB IN(0) OUT(0)
}

PROGRAM Simulation {
    PrepAB OUT(0)
    Measure IN(0)
}
"""

    def test_emits_select_block_with_both_requires(self, tmp_path):
        from deq.cli.jit import jit_compile_program_to_file

        # Delegate to the same code path the CLI runs; it writes the
        # ``.deq.jit`` binary and a sibling ``.stim`` we can read back.
        jit_out = tmp_path / "prep.deq.jit"
        jit_compile_program_to_file(
            build_jit_library(parse(self._SOURCE)),
            parse(self._SOURCE),
            str(jit_out),
            program="Simulation",
        )
        text = (tmp_path / "prep.stim").read_text(encoding="utf-8")

        # Exactly one flat QDK SELECT containing both sub-gadgets' REQUIREs.
        assert text.count("SELECT {") == 1
        require_lines = [
            line.strip()
            for line in text.splitlines()
            if line.strip().startswith("REQUIRE")
        ]
        assert (
            len(require_lines) == 2
        ), f"expected 2 REQUIREs (one per sub-gadget PRESELECT), got {require_lines}"
        # PrepA has parity 0 -> no negation.
        assert require_lines[0] == "REQUIRE rec[-1]"
        # PrepB has parity 1 -> exactly one negation on the first target.
        assert require_lines[1] == "REQUIRE !rec[-1]"


def _synthetic_gadget(source: str, name: str) -> GadgetDefinition:
    deq_file = parse(source)
    codes = {
        definition.name: definition
        for definition in deq_file.definitions
        if isinstance(definition, CodeDefinition)
    }
    gadgets = {
        definition.name: definition
        for definition in deq_file.definitions
        if isinstance(definition, GadgetDefinition)
    }
    composes = {
        definition.name: definition
        for definition in deq_file.definitions
        if isinstance(definition, ComposeDefinition)
    }
    return compose_to_synthetic_gadget(composes[name], gadgets, composes, codes)


class TestComposeQubitAllocation:
    def test_repeat_allocates_fresh_scratch_ancillas(self) -> None:
        synthetic = _synthetic_gadget(
            """
            CODE Code[[3,1,1]] {
                LOGICAL X0*X1*X2 Z0*Z1*Z2
                STABILIZER Z0*Z1 Z1*Z2
            }
            GADGET Idle {
                INPUT Code 0 1 2
                R 3 4
                CX 0 3 1 4
                M 3 4
                OUTPUT Code 0 1 2
            }
            COMPOSE Idle3 {
                INPUT Code 0
                REPEAT 3 { Idle 0 }
                OUTPUT Code 0
            }
            """,
            "Idle3",
        )
        reset_targets = [
            [
                target.index
                for target in statement.targets
                if isinstance(target, QubitTarget)
            ]
            for statement in synthetic.body
            if isinstance(statement, Instruction) and statement.name == "R"
        ]
        assert reset_targets == [[3, 4], [5, 6], [7, 8]]

    def test_padding_values_are_not_relabelled_as_qubits(self) -> None:
        synthetic = _synthetic_gadget(
            """
            CODE Q[[1,1,1]] { LOGICAL X0 Z0 }
            GADGET Pad {
                INPUT Q 5
                R 1
                CX 1 5
                MPAD 0 1
                OUTPUT Q 5
            }
            COMPOSE Padded {
                INPUT Q 0
                INPUT Q 1
                Pad 1
                OUTPUT Q 0
                OUTPUT Q 1
            }
            """,
            "Padded",
        )
        targets = {
            statement.name: [
                target.index
                for target in statement.targets
                if isinstance(target, QubitTarget)
            ]
            for statement in synthetic.body
            if isinstance(statement, Instruction)
        }
        assert targets == {"R": [2], "CX": [2, 1], "MPAD": [0, 1]}

    def test_distinct_output_register_gets_fresh_qubits(self) -> None:
        synthetic = _synthetic_gadget(
            """
            CODE Code[[2,1,1]] {
                LOGICAL X0*X1 Z0*Z1
                STABILIZER Z0*Z1
            }
            GADGET Move {
                INPUT Code 0 1
                R 2 3
                CX 0 2 1 3
                OUTPUT Code 2 3
            }
            COMPOSE Moved {
                INPUT Code 0
                Move 0
                OUTPUT Code 0
            }
            """,
            "Moved",
        )
        cnot = next(
            statement
            for statement in synthetic.body
            if isinstance(statement, Instruction) and statement.name == "CX"
        )
        assert [
            target.index for target in cnot.targets if isinstance(target, QubitTarget)
        ] == [0, 2, 1, 3]
