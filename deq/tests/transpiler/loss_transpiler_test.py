"""Inferred loss compiler tests, driven by the annotated file text.

These assert on the ``annotate`` output (and its round-trip) rather
than on loss-model proto internals, which keeps them compact and close to what
a user inspects.
"""

from google.protobuf.json_format import MessageToDict
import pytest

from deq.circuit.parser import parse
from deq.cli.strip_tags import strip_jit_library
from deq.cli.jit import jit_compile_program_to_file
from deq.transpiler.jit_annotate import annotate as render_annotated
from deq.transpiler.jit_library_builder import build_jit_library
from deq.transpiler.loss import (
    GateLossPolicy,
    NeutralAtomLossModel,
    QdkLossConfig,
    TrappedIonLossModel,
)


class _PropagatingNeutralAtomLossModel(NeutralAtomLossModel):
    config = QdkLossConfig(gate_policies=(("cz", GateLossPolicy.PROPAGATE),))

# The loss-decoding paper's data-loss CNOT chain: qubit 0 is lost at five points
# along its lifetime, pushed through CNOTs, then measured.
_PAPER = """
CODE Reg [[5,5,1]] {
    LOGICAL X0 Z0
    LOGICAL X1 Z1
    LOGICAL X2 Z2
    LOGICAL X3 Z3
    LOGICAL X4 Z4
}
GADGET PaperDataLoss {
    INPUT Reg 0 1 2 3 4
    LOSS_ERROR(0.1) 0
    CX 1 0
    LOSS_ERROR(0.1) 0
    CX 0 2
    LOSS_ERROR(0.1) 0
    CX 0 3
    LOSS_ERROR(0.1) 0
    CX 4 0
    LOSS_ERROR(0.1) 0
    M 0
    OUTPUT Reg 0 1 2 3 4
}
"""

_MINIMAL = """
CODE Q [[1,1,1]] { LOGICAL X0 Z0 }
GADGET Loss1 {
    INPUT Q 0
    LOSS_ERROR(0.2) 0
    M 0
    OUTPUT Q 0
}
"""


def _loss_lines(rendered: str) -> list[str]:
    return [
        line.strip()
        for line in rendered.splitlines()
        if line.lstrip().startswith("LOSS(")
    ]


def test_forward_loss_annotation_round_trips() -> None:
    for source in (_PAPER, _MINIMAL):
        qfile = parse(source)
        rendered = render_annotated(qfile)
        original, _ = strip_jit_library(build_jit_library(qfile))
        annotated, _ = strip_jit_library(build_jit_library(parse(rendered)))
        assert original == annotated


def test_jit_library_records_loss_strategy_metadata() -> None:
    library = build_jit_library(parse(_MINIMAL))

    assert (
        MessageToDict(library.metadata)["loss_strategy"]
        == NeutralAtomLossModel.config.to_json_object()
    )


def test_neutral_atom_model_emits_source_envelope_and_herald_metadata() -> None:
    gadget = build_jit_library(
        parse(_MINIMAL), loss_model=NeutralAtomLossModel()
    ).gadget_types[0]
    (loss,) = gadget.base.loss_model.losses

    assert list(loss.loss_measurements) == [0]
    assert list(loss.source_errors)
    assert list(gadget.errors)


def test_correlated_loss_sites_compile_without_splitting_joint_events():
    source = """GADGET G {
        R 7 9
        CORRELATED_ERROR(0.1) L7
        ELSE_CORRELATED_ERROR(0.1111111111111111) L9
        ELSE_CORRELATED_ERROR(0.125) L7 L9
        M 7 9
        READOUT rec[-2] rec[-1]
    }"""
    parsed = parse(source)
    gadget = build_jit_library(parsed).gadget_types[0]
    losses = gadget.base.loss_model.losses
    assert [loss.probability for loss in losses] == pytest.approx([0.1] * 3)
    assert [list(loss.loss_measurements) for loss in losses] == [[0], [1], [0, 1]]
    assert all(loss.source_errors for loss in losses)
    original, _ = strip_jit_library(build_jit_library(parsed))
    annotated, _ = strip_jit_library(build_jit_library(parse(render_annotated(parsed))))
    assert original == annotated


@pytest.mark.parametrize("start", ["E", "CORRELATED_ERROR"])
@pytest.mark.parametrize("first_targets", ["L0", "X0", "L0 X1"])
@pytest.mark.parametrize(
    "composition",
    [
        "",
        "COMPOSE C { G }",
        "COMPOSE Inner { G } COMPOSE C { Inner }",
        "COMPOSE C { G } ACTION { MPAD 0 }",
    ],
)
def test_loss_metadata_follows_its_source_without_splitting_correlated_chains(
    start, first_targets, composition
):
    source = f"""GADGET G {{
        R 0 1
        {start}(0.1) {first_targets}
        ELSE_CORRELATED_ERROR(0.2) L1
        ELSE_CORRELATED_ERROR(0.3) L0 L1
        LOSS_ERROR(0.4) 0 1
        M 0 1
        READOUT rec[-2] rec[-1]
    }}"""
    parsed = parse(source + composition)
    rendered = render_annotated(parsed)
    lines = [line.strip() for line in rendered.splitlines()]
    gadget_name = "C" if composition else "G"
    body_start = lines.index(f"GADGET {gadget_name} {{") + 1
    lines = lines[body_start : lines.index("}", body_start)]
    statements = [line for line in lines if not line.startswith("@METADATA")]
    loss_lines = [line for line in statements if line.startswith("LOSS(")]
    chain_loss_count = 2 if first_targets == "X0" else 3
    chain_end = statements.index("ELSE_CORRELATED_ERROR(0.3) L0 L1")
    independent_source = statements.index("LOSS_ERROR(0.4) 0 1")

    assert len(loss_lines) == chain_loss_count + 2
    assert statements[chain_end + 1 : chain_end + 1 + chain_loss_count] == loss_lines[
        :chain_loss_count
    ]
    assert statements[independent_source + 1 : independent_source + 3] == loss_lines[
        chain_loss_count:
    ]
    assert all(
        line.startswith("LOSS(0.4)") for line in loss_lines[chain_loss_count:]
    )
    assert not any(line.startswith("LOSS(") for line in statements[:chain_end])
    assert all(
        line.endswith(f"# L{index}") for index, line in enumerate(loss_lines)
    )
    original, _ = strip_jit_library(build_jit_library(parsed))
    annotated, _ = strip_jit_library(build_jit_library(parse(rendered)))
    assert original == annotated


def test_mixed_correlated_loss_preserves_the_compiled_pauli_prior():
    parsed = parse("""GADGET G {
        R 0 1 2
        CORRELATED_ERROR(0.25) L0
        ELSE_CORRELATED_ERROR(0.2) L0 X1 Y2
        M 0 1 2
        READOUT rec[-2]
        READOUT rec[-1]
    }""")
    library = build_jit_library(parsed)
    gadget = library.gadget_types[0]
    (pauli_error,) = [error for error in gadget.errors if error.base.probability > 0]
    assert pauli_error.base.probability == pytest.approx(0.75 * 0.2)
    assert list(pauli_error.base.readout_flips) == [0, 1]
    losses = gadget.base.loss_model.losses
    assert [loss.probability for loss in losses] == pytest.approx([0.25, 0.15])
    assert MessageToDict(losses[0].metadata)["co"] == 1
    mixed_meta = MessageToDict(losses[1].metadata)
    assert mixed_meta["co_pauli"] == 0
    assert mixed_meta["co_skip"]
    original, _ = strip_jit_library(library)
    annotated, _ = strip_jit_library(build_jit_library(parse(render_annotated(parsed))))
    assert original == annotated


def test_compose_remaps_correlated_loss_and_pauli_metadata():
    parsed = parse("""GADGET G {
        R 0 1 2
        CORRELATED_ERROR(0.2) X1
        ELSE_CORRELATED_ERROR(0.25) L0
        ELSE_CORRELATED_ERROR(0.3333333333333333) L0 X1 Y2
        M 0 1 2
        READOUT rec[-3]
        READOUT rec[-2]
        READOUT rec[-1]
    }
    COMPOSE Two {
        G
        G
    }""")
    library = build_jit_library(parsed)
    composed = next(gt for gt in library.gadget_types if gt.base.name == "Two")
    losses = composed.base.loss_model.losses
    assert len(losses) == 4
    # First G: E0 -> L0 -> L1 (co_pauli=E1), Second G: E2 -> L2 -> L3 (co_pauli=E3)
    e0_meta = MessageToDict(composed.errors[0].base.metadata)
    assert e0_meta["co"] == "L0"
    assert MessageToDict(losses[0].metadata)["co"] == 1
    second_err_index = next(
        index
        for index, err in enumerate(composed.errors)
        if index > 0 and MessageToDict(err.base.metadata).get("co") == "L2"
    )
    assert second_err_index > 0
    assert MessageToDict(losses[2].metadata)["co"] == 3
    assert MessageToDict(losses[3].metadata)["co_pauli"] > MessageToDict(losses[1].metadata)["co_pauli"]
    original, _ = strip_jit_library(library)
    annotated, _ = strip_jit_library(build_jit_library(parse(render_annotated(parsed))))
    assert original == annotated


def test_a_companion_with_the_footprint_of_the_loss_is_not_skipped() -> None:
    """Without the M of each qubit, an X error on the companion looks like one of the envelope."""
    source = "GADGET G {{ R 0 1 E(0.1) L0 X1 {} READOUT rec[-1] }}"
    for measurement, expected in (("M 0 1", {"co_pauli": 0, "co_skip": [0]}), ("MPP Z0*Z1", {"co_pauli": 0})):
        [loss] = build_jit_library(parse(source.format(measurement))).gadget_types[0].base.loss_model.losses
        assert MessageToDict(loss.metadata) == expected


def test_alternatives_are_linked_in_source_order() -> None:
    """Separate chains and channels stay separate, also right after each other."""
    source = """GADGET G {
        R 0 1
        E(0.1) X0
        ELSE_CORRELATED_ERROR(0.1) L1
        ELSE_CORRELATED_ERROR(0.1) X1
        E(0.1) X1
        ELSE_CORRELATED_ERROR(0.1) X0
        PAULI_CHANNEL_1(0.1, 0.1, 0) 0
        LOSS_ERROR(0.1) 0
        M 0 1
        READOUT rec[-2]
        READOUT rec[-1]
    }"""
    [gadget] = build_jit_library(parse(source)).gadget_types
    links = [MessageToDict(error.base.metadata).get("co") for error in gadget.errors[:6]]
    assert links == ["L0", None, 3, None, 5, None]
    assert [MessageToDict(loss.metadata) for loss in gadget.base.loss_model.losses] == [{"co": "E1"}, {}]


@pytest.mark.parametrize(
    ("noise", "declared", "errors", "losses"),
    [
        ("E(0.1) X1 ELSE_CORRELATED_ERROR(0.2) X0 ELSE_CORRELATED_ERROR(0.3) L1", "", [{"co": "L0"}, {}], [{}]),
        ("E(0.1) X1 ELSE_CORRELATED_ERROR(0.2) X0", "", [{}], []),
        ("E(0.1) L1 ELSE_CORRELATED_ERROR(0.2) X0", "", [{}, {}], [{}]),
        (
            "E(0.1) L1 X0 ELSE_CORRELATED_ERROR(0.2) L0 X1 ELSE_CORRELATED_ERROR(0.3) X1",
            "",
            [{}, {}, {}],
            [{"co": 1}, {"co": "E1", "co_pauli": 0, "co_skip": [0]}],
        ),
        (
            "",
            "@METADATA_OVERRIDE(co=1) ERROR(0.1) OUT1.LX0 @METADATA_OVERRIDE(co=1) ERROR(0.1) OUT0.LX0",
            [{}],
            [],
        ),
    ],
    ids=["skipped", "last", "last after a loss", "companion", "cycle"],
)
def test_links_leave_out_errors_that_a_composition_drops(
    noise: str, declared: str, errors: list[dict], losses: list[dict]
) -> None:
    """Qubit 0 is never measured, so that an X error on it flips nothing in the composition."""
    library = build_jit_library(parse(f"""CODE T [[1,1,1]] {{ LOGICAL X0 Z0 }}
    GADGET Prepare {{ R 0 1 {noise} OUTPUT T 0 OUTPUT T 1 {declared} }}
    GADGET Measure {{ INPUT T 0 INPUT T 1 M 1 READOUT rec[-1] }}
    COMPOSE Both {{ Prepare 0 1 Measure 0 1 }}"""))
    [both] = (gadget for gadget in library.gadget_types if gadget.base.name == "Both")
    assert [MessageToDict(error.base.metadata) for error in both.errors] == errors
    assert [MessageToDict(loss.metadata) for loss in both.base.loss_model.losses] == losses
    assert not any(error.base.HasField("metadata") and not error.base.metadata.fields for error in both.errors)


def test_composed_correlated_loss_remaps_physical_targets(tmp_path):
    import qdk.stim

    source = parse("""GADGET G {
        R 7 9
        CORRELATED_ERROR(0.1) L7 L9
        M 7 9
        READOUT rec[-2] rec[-1]
    }
    COMPOSE Twice { G G }
    PROGRAM Run { Twice }
    """)
    library = build_jit_library(source)
    output = tmp_path / "loss.deq.jit"
    jit_compile_program_to_file(library, source, str(output), program="Run")
    stim_text = output.with_suffix(".stim").read_text() if output.with_suffix(".stim").exists() else (tmp_path / "loss.stim").read_text()
    assert "L7" not in stim_text and "L9" not in stim_text
    qdk.stim.compile(stim_text)


def test_neutral_atom_model_relocates_loss_through_swap() -> None:
    source = """
    CODE Pair [[2,2,1]] {
        LOGICAL X0 Z0
        LOGICAL X1 Z1
    }
    GADGET G {
        INPUT Pair 0 1
        LOSS_ERROR(0.1) 0
        SWAP 0 1
        M 0 1
        OUTPUT Pair 0 1
    }
    """
    gadget = build_jit_library(
        parse(source), loss_model=NeutralAtomLossModel()
    ).gadget_types[0]

    assert list(gadget.base.loss_model.losses[0].loss_measurements) == [1]


def test_propagated_branches_keep_causal_links_to_later_sources() -> None:
    source = """
    GADGET G {
        LOSS_ERROR(0.1) 0
        CZ 0 1
        LOSS_ERROR(0.2) 0
        LOSS_ERROR(0.3) 1
        M 0 1
    }
    """
    gadget = build_jit_library(
        parse(source), loss_model=_PropagatingNeutralAtomLossModel()
    ).gadget_types[0]
    parent, first_branch, second_branch = gadget.base.loss_model.losses

    assert list(parent.child_losses) == [1, 2]
    assert list(parent.loss_measurements) == []
    assert list(first_branch.loss_measurements) == [0]
    assert list(second_branch.loss_measurements) == [1]


def test_compose_preserves_propagated_branch_successor() -> None:
    source = """
    CODE C [[1,1,1]] { LOGICAL X0 Z0 }
    GADGET A {
        LOSS_ERROR(0.1) 0
        CZ 0 1
        LOSS_ERROR(0.2) 0
        R 1
        OUTPUT C 0
    }
    GADGET B {
        INPUT C 0
        M 0
    }
    COMPOSE Chain {
        A 0
        B 0
    }
    """
    library = build_jit_library(
        parse(source), loss_model=_PropagatingNeutralAtomLossModel()
    )
    chain = next(gadget for gadget in library.gadget_types if gadget.base.name == "Chain")
    parent, child = chain.base.loss_model.losses

    assert list(parent.child_losses) == [1]
    assert list(parent.loss_measurements) == []
    assert list(child.loss_measurements) == [0]


def test_trapped_ion_cz_residual_becomes_continuation_error() -> None:
    source = """
    CODE Pair [[2,2,1]] {
        LOGICAL X0 Z0
        LOGICAL X1 Z1
    }
    GADGET G {
        INPUT Pair 0 1
        LOSS_ERROR(0.1) 0
        CZ 0 1
        M 0
        OUTPUT Pair 0 1
    }
    """
    gadget = build_jit_library(
        parse(source), loss_model=TrappedIonLossModel()
    ).gadget_types[0]
    (loss,) = gadget.base.loss_model.losses
    continuation_errors = [gadget.errors[index] for index in loss.continuation_errors]

    assert any(list(error.base.residual) == [2] for error in continuation_errors)


def test_paper_loss_chain_has_one_herald_at_the_end() -> None:
    rendered = render_annotated(parse(_PAPER))
    # Source losses (one per LOSS_ERROR); the entering-loss ``LOSS(IN...)`` lines
    # for the input port are counted separately below.
    source_lines = [
        line for line in _loss_lines(rendered) if not line.startswith("LOSS(IN")
    ]
    # One declared source loss per LOSS_ERROR.
    assert len(source_lines) == 5
    # The chain is heralded by the single terminal measurement M0: only the
    # last loss detects it directly; the rest inherit it through child links.
    assert sum("M0" in line for line in source_lines) == 1
    assert "M0" in source_lines[-1]


def test_lost_controlled_pauli_target_dephases_control_in_z() -> None:
    for gate in ("CX", "CY"):
        source = f"""
        CODE Pair [[2,2,1]] {{
            LOGICAL X0 Z0
            LOGICAL X1 Z1
        }}
        GADGET G {{
            INPUT Pair 0 1
            LOSS_ERROR(0.1) 1
            {gate} 0 1
            M 1
            OUTPUT Pair 0 1
        }}
        """
        gadget = build_jit_library(parse(source)).gadget_types[0]
        (loss,) = gadget.base.loss_model.losses
        generator_errors = [
            gadget.errors[index]
            for index in (*loss.source_errors, *loss.continuation_errors)
        ]

        assert all(error.base.tag.endswith("1") for error in generator_errors)
        residual_span = {frozenset()}
        for error in generator_errors:
            residual = frozenset(error.base.residual)
            residual_span.update(
                candidate ^ residual for candidate in tuple(residual_span)
            )
        assert frozenset({0}) in residual_span
        assert frozenset({1}) not in residual_span


def test_lost_record_control_adds_target_continuation_error() -> None:
    source = """
    CODE Pair [[2,2,1]] {
        LOGICAL X0 Z0
        LOGICAL X1 Z1
    }
    GADGET G {
        INPUT Pair 0 1
        LOSS_ERROR(0.1) 1
        M 1
        CX rec[-1] 0
        OUTPUT Pair 0 1
    }
    """
    gadget = build_jit_library(parse(source)).gadget_types[0]
    (loss,) = gadget.base.loss_model.losses
    continuation_errors = [gadget.errors[index] for index in loss.continuation_errors]

    assert list(loss.loss_measurements) == [0]
    assert any(error.base.tag.endswith("X0") for error in continuation_errors)


def test_loss_error_is_followed_by_authoritative_loss_metadata() -> None:
    rendered = render_annotated(parse(_PAPER))
    assert (
        "@SIMULATE_ONLY\n"
        "    LOSS_ERROR(0.1) 0\n"
        "    LOSS(0.1) SE0 SE1 CE0 CE2 L1  # L0"
    ) in rendered
    assert "ERROR(0.0) OUT0.LX2 OUT0.LX3 OUT0.LX4  # E0" in rendered


def test_continuation_generators_reference_canonical_error_rows() -> None:
    lines = render_annotated(parse(_PAPER)).splitlines()
    loss_line = next(
        line for line in lines if line.strip().startswith("LOSS(0.1) SE0 SE1")
    )
    assert "CE2" in loss_line
    assert any(line.strip().endswith("# E2") for line in lines)


def test_degenerate_generators_share_canonical_error_indices() -> None:
    rendered = render_annotated(parse(_PAPER))
    source_losses = [
        line.strip()
        for line in rendered.splitlines()
        if line.lstrip().startswith("LOSS(0.1)")
    ]
    # L0 and L2 re-randomize qubit 0 before different CX gates, yet both
    # insertions project onto the same footprint and share one error row.
    assert "CE2" in source_losses[0]
    assert "CE2" in source_losses[2]


def test_multi_target_gates_and_swap_round_trip() -> None:
    # Multi-pair CX (one merged decomposed layer) and a native SWAP (loss
    # relabelling) both used to overflow the loss-injection boundary and trip
    # the "each mechanism must be injected exactly once" assertion. Verify the
    # forward transpiler now annotates and round-trips them byte-for-byte.
    qfile = parse(
        """
        CODE C [[6,1,1]] { LOGICAL X0*X1*X2*X3*X4*X5 Z0 }
        GADGET G {
            INPUT C 0 1 2 3 4 5
            RZ 3 4
            CX 0 3 1 4
            SWAP 3 0 4 1
            LOSS_ERROR(0.1) 0 1
            CX 2 0 2 1
            MZ 3 4
            OUTPUT C 0 1 2 3 4 5
        }
        """
    )
    rendered = render_annotated(qfile)
    orig, _ = strip_jit_library(build_jit_library(qfile))
    anno, _ = strip_jit_library(build_jit_library(parse(rendered)))
    assert orig == anno


_PAPER_WITH_NOISE = """
CODE Reg [[5,5,1]] {
    LOGICAL X0 Z0
    LOGICAL X1 Z1
    LOGICAL X2 Z2
    LOGICAL X3 Z3
    LOGICAL X4 Z4
}
GADGET PaperDataLossNoise {
    INPUT Reg 0 1 2 3 4
    LOSS_ERROR(0.1) 0
    Z_ERROR(0.001) 0
    CX 1 0
    LOSS_ERROR(0.1) 0
    CX 0 2
    LOSS_ERROR(0.1) 0
    CX 0 3
    LOSS_ERROR(0.1) 0
    CX 4 0
    LOSS_ERROR(0.1) 0
    M 0
    OUTPUT Reg 0 1 2 3 4
}
"""


def test_regular_noise_errors_are_emitted_beside_source() -> None:
    lines = render_annotated(parse(_PAPER_WITH_NOISE)).splitlines()
    error_line = next(
        i for i, line in enumerate(lines) if "ERROR(0.001)" in line and "# E0" in line
    )
    output_line = next(
        i for i, line in enumerate(lines) if line.strip().startswith("OUTPUT ")
    )
    assert error_line < output_line


def test_loss_generators_dedup_against_regular_errors() -> None:
    rendered = render_annotated(parse(_PAPER_WITH_NOISE))
    # The Z source generator of the first loss has the same footprint as the
    # Z_ERROR(0.001) noise (error E0), so the LOSS line references E0 instead
    # of appending a duplicate generator row.
    first_loss = next(
        line.strip()
        for line in rendered.splitlines()
        if line.lstrip().startswith("LOSS(0.1)")
    )
    assert "SE0" in first_loss


def test_paper_with_noise_round_trips() -> None:
    qfile = parse(_PAPER_WITH_NOISE)
    rendered = render_annotated(qfile)
    orig, _ = strip_jit_library(build_jit_library(qfile))
    anno, _ = strip_jit_library(build_jit_library(parse(rendered)))
    assert orig == anno


def test_user_noise_and_loss_errors_round_trip_in_source_order() -> None:
    qfile = parse(
        """
        CODE C [[2,2,1]] {
            LOGICAL X0 Z0
            LOGICAL X1 Z1
        }
        GADGET G {
            INPUT C 0 1
            LOSS_ERROR(0.1) 0
            Z_ERROR(0.001) 0
            ERROR(0.002) LX1
            M 0
            OUTPUT C 0 1
        }
        """
    )

    rendered = render_annotated(qfile)
    original, _ = strip_jit_library(build_jit_library(qfile))
    annotated, _ = strip_jit_library(build_jit_library(parse(rendered)))

    lines = rendered.splitlines()
    declared_error_line = next(
        index
        for index, line in enumerate(lines)
        if line.lstrip().startswith("ERROR(0.002)")
    )
    measurement_line = next(
        index for index, line in enumerate(lines) if line.strip() == "M 0"
    )
    noise_error_line = next(
        index
        for index, line in enumerate(lines)
        if line.lstrip().startswith("ERROR(0.001)")
    )
    assert noise_error_line < declared_error_line
    assert declared_error_line < measurement_line
    assert lines[noise_error_line].endswith("# E0")
    assert lines[declared_error_line].endswith("# E1")
    assert original == annotated


def test_loss_generators_are_probability_zero() -> None:
    rendered = render_annotated(parse(_PAPER))
    # Loss-induced generators are footprint-only: activated by the herald at
    # runtime, so their static ERROR rows carry probability 0.
    error_lines = [
        line.strip()
        for line in rendered.splitlines()
        if line.lstrip().startswith("ERROR(")
    ]
    assert error_lines
    assert all(line.startswith("ERROR(0.0)") for line in error_lines)


def test_minimal_forward_loss_emits_single_loss() -> None:
    rendered = render_annotated(parse(_MINIMAL))
    # One source loss from the single LOSS_ERROR; the input port additionally
    # yields one ``LOSS(IN...)`` entering-loss line.
    source_lines = [
        line for line in _loss_lines(rendered) if not line.startswith("LOSS(IN")
    ]
    assert len(source_lines) == 1
    assert source_lines[0].startswith("LOSS(0.2)")
    assert "M0" in source_lines[0]


def test_entering_loss_generator_uses_input_loss_origin() -> None:
    rendered = render_annotated(parse(_MINIMAL))
    assert "ERROR(0.0) OUT0.LZ0  # E0" in rendered
    assert "LOSS(IN0.L0) CE0 L0" in rendered
