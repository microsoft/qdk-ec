"""Tests for :mod:`deq.transpiler.jit_library_builder`."""

import warnings
from pathlib import Path

import pytest
import stim

from deqagram import CodeDefinition, GadgetDefinition, Instruction, ProgramDefinition
from deq.circuit.parser import parse, parse_file, render_and_parse_file
from deq.cli.jit import compile_program_for_jit
from deq.compiler.jit_compiler import static_jit_compiler
from deq.proto import deq_jit_pb2 as jit_pb
from deq.spec.canonical import canonicalize
from deq.transpiler.jit_library_builder import (
    build_jit_library,
    build_jit_library_artifacts,
    build_jit_program,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
REP_DEQ = (
    REPO_ROOT / "tests" / "circuit" / "repetition_code" / "repetition_code_d3.deq"
)


def test_build_library_on_repetition_code_d3() -> None:
    qfile = parse_file(str(REP_DEQ))
    library = build_jit_library(qfile)

    # 1 CODE → 1 port type; 5 GADGET defs (PrepareZ, MeasureZ, Syndrome,
    # NOP) — ComposeDefinitions (FTSyndrome, FTPrepareZ) are not GADGETs.
    port_names = [pt.base.name for pt in library.port_types]
    assert port_names == ["RepetitionCode"]
    gadget_names = [gt.base.name for gt in library.gadget_types]
    assert "PrepareZ" in gadget_names
    assert "MeasureZ" in gadget_names
    assert "Syndrome" in gadget_names
    assert "NOP" in gadget_names

    # Auto-assigned ids must be unique and start from 1.
    ptypes = sorted(pt.base.ptype for pt in library.port_types)
    assert ptypes == list(range(1, len(ptypes) + 1))
    gtypes = sorted(gt.base.gtype for gt in library.gadget_types)
    assert gtypes == list(range(1, len(gtypes) + 1))

    gadget_by_name = {gt.base.name: gt for gt in library.gadget_types}

    prepare_z = gadget_by_name["PrepareZ"]
    assert len(prepare_z.finished_checks) == 0
    assert len(prepare_z.unfinished_checks) == 2
    assert len(prepare_z.base.measurements) == 0
    assert len(prepare_z.base.inputs) == 0
    assert len(prepare_z.base.outputs) == 1
    # Each unfinished check's remaining present measurements are *only*
    # input-virtual/internal — the output stabilizer is implied by index.
    for check in prepare_z.unfinished_checks:
        for m in check.measurements:
            # PrepareZ has no inputs and no internal measurements in the
            # present list after stripping the OV.
            # (The drop leaves 0 measurements because the check consists
            # only of that single output stabilizer.)
            pytest.fail(f"unexpected present measurement {m}")

    syndrome = gadget_by_name["Syndrome"]
    # Syndrome: 2 input virtuals + 2 internal (M 1 3) + 2 output virtuals
    # → 2 unfinished checks, and up to a few finished checks depending on
    # the derived row-space basis.
    assert len(syndrome.base.inputs) == 1
    assert len(syndrome.base.outputs) == 1
    assert len(syndrome.base.measurements) == 2
    assert len(syndrome.unfinished_checks) == 2
    # Every present measurement index must be within bounds and, when
    # targeting the input port, within that port's stabilizer list.
    input_ptype = syndrome.base.inputs[0].ptype
    input_port = next(pt for pt in library.port_types if pt.base.ptype == input_ptype)
    num_input_stabs = len(input_port.stabilizers)
    for check in list(syndrome.finished_checks) + list(syndrome.unfinished_checks):
        for m in check.measurements:
            if m.HasField("input_port"):
                assert m.input_port == 0
                assert m.measurement_index < num_input_stabs
            else:
                assert m.measurement_index < len(syndrome.base.measurements)


@pytest.mark.parametrize("loss_fraction", ["0", "0.7"])
def test_build_library_on_fire_ice(loss_fraction: str) -> None:
    source = render_and_parse_file(
        str(REPO_ROOT / "tests/circuit/fixtures/fire_ice.deq"),
        mako_defs={"p": "0.001", "loss_fraction": loss_fraction},
        skip_mako_warning=True,
    )
    code = next(item for item in source.definitions if isinstance(item, CodeDefinition) and item.name == "FireIce")
    measurement = next(item for item in source.definitions if isinstance(item, GadgetDefinition) and item.name == "MeasureCapacityZ")
    instructions = [item for item in measurement.body if isinstance(item, Instruction)]
    has_loss = float(loss_fraction) > 0
    expected_instructions = ["X_ERROR", "LOSS_ERROR", "M"] if has_loss else ["X_ERROR", "M"]
    assert [instruction.name for instruction in instructions] == expected_instructions
    for instruction in instructions:
        assert [target.index for target in instruction.targets] == list(range(code.n))
    assert float(instructions[0].arguments[0]) == pytest.approx(0.001 * (1 - float(loss_fraction)))
    if has_loss:
        assert float(instructions[1].arguments[0]) == pytest.approx(0.001 * float(loss_fraction))
    library = build_jit_library(source)
    if not has_loss:
        assert not any(gadget.base.HasField("loss_model") for gadget in library.gadget_types)
    preparation = next(gadget for gadget in library.gadget_types if gadget.base.name == "PrepareCapacityMPP")
    assert not preparation.base.inputs and len(preparation.base.outputs) == 1
    assert len(preparation.base.measurements) == 20
    assert any(isinstance(definition, ProgramDefinition) and definition.name == "CodeCapacityZMemory"
               for definition in source.definitions)
    readout = next(gadget for gadget in library.gadget_types if gadget.base.name == "MeasureCapacityZ")
    assert len(readout.base.readouts) == 2
    assert len(readout.base.measurements) == 20
    assert len(readout.finished_checks) == 9
    assert readout.base.HasField("loss_model") == has_loss


def test_build_library_with_non_clifford_gates() -> None:
    library = build_jit_library(parse("""
        GADGET G {
            RX 0
            T 0
            Z_ERROR(0.01) 0
            MX 0
        }
    """))
    gadget = library.gadget_types[0]
    assert len(gadget.base.measurements) == 1
    assert len(gadget.finished_checks) == 0


@pytest.mark.parametrize("gate", [
    "TPP Z0*Z1", "TPP_DAG Z0*Z1", "R_PAULI(0.125) Z0*Z1", "R_ZZ(0.125) 0 1",
])
def test_pauli_rotation_preserves_joint_commuting_check(gate):
    library = build_jit_library(parse(f"""
        GADGET G {{
            RX 0 1
            {gate}
            MPP X0*X1
        }}
    """))
    assert len(library.gadget_types[0].finished_checks) == 1


@pytest.mark.parametrize("gate", [
    "CH 0 1", "CCX 0 1 2", "CCZ 0 1 2", "U3(0.25,0.125,-0.375) 0",
    "U(0.25,0.125,-0.375) 0", "R_XX(0.2) 0 1", "R_YY(0.2) 0 1",
])
def test_build_library_with_extended_qdk_gate(gate):
    library = build_jit_library(parse(f"GADGET G {{ R 0 1 2 {gate} M 0 1 2 }}"))
    assert len(library.gadget_types[0].base.measurements) == 3


@pytest.mark.parametrize("gate", ["T 0", "R_ZZ(0.125) 0 1", "TPP Z0*Z1", "CCZ 0 1 2"])
def test_non_clifford_input_readout_uses_ancilla_capacity(gate):
    library = build_jit_library(parse(f"""
        CODE C [[1,1,1]] {{ LOGICAL X0 Z0 }}
        GADGET G {{ INPUT C 0 {gate} M 0 READOUT M0 }}
    """))
    propagation = library.gadget_types[0].base.readout_propagation
    assert set(zip(propagation.i, propagation.j)) == {(0, 1)}


@pytest.mark.parametrize("gate,expected", [
    ("T", {(1, 1)}),
    ("U3(0.25,-0.5,0.5)", {(0, 0)}),
    ("U3(0.25,0,0)", {(0, 0), (0, 1)}),
    ("U3(0,0.125,0.375)", {(1, 1)}),
    ("U3(0.25,0.125,-0.375)", set()),
])
def test_non_clifford_port_propagation_preserves_only_commuting_flows(gate, expected) -> None:
    library = build_jit_library(parse(f"""
        CODE C [[1,1,1]] {{ LOGICAL X0 Z0 }}
        GADGET G {{
            INPUT C 0
            {gate} 0
            OUTPUT C 0
        }}
    """))
    propagation = library.gadget_types[0].base.correction_propagation
    assert set(zip(propagation.i, propagation.j)) == expected


@pytest.mark.parametrize("rotation,qubit_count,expected_propagation", [
    ("", 10, {(0, 0), (1, 1)}),
    ("T 9", 11, {(1, 1)}),
])
def test_logical_flow_uses_lowered_qubit_count(
    monkeypatch, rotation, qubit_count, expected_propagation
):
    from deq.transpiler import jit_noise_builder
    from deq.transpiler.jit_transpiler import PortColumnLayout

    code, gadget = parse(f"""
        CODE C [[1,1,1]] {{ LOGICAL X0 Z0 }}
        GADGET G {{
            INPUT C 9
            @SIMULATE_ONLY
            X 99
            {rotation}
            OUTPUT C 9
        }}
    """).definitions
    codes = {code.name: code}
    observed_counts = []
    original_build_port_paulis = jit_noise_builder.build_port_paulis

    def build_port_paulis(ports, codes, num_qubits):
        observed_counts.append(num_qubits)
        return original_build_port_paulis(ports, codes, num_qubits)

    monkeypatch.setattr(jit_noise_builder, "build_port_paulis", build_port_paulis)
    physical, propagation, flips = jit_noise_builder._compute_pc_logical_via_flows(
        gadget,
        codes,
        input_ports=gadget.input_ports,
        output_ports=gadget.output_ports,
        output_layout=PortColumnLayout(gadget.output_ports, codes),
    )
    assert observed_counts == [qubit_count, qubit_count]
    assert physical == []
    assert propagation == expected_propagation
    assert flips == set()


@pytest.mark.parametrize("gate,basis,error", [
    ("T", "Z", "X"), ("R_X(0.25)", "X", "Z"), ("R_Y(0.25)", "Y", "X"),
    ("U3(0.25,-0.5,0.5)", "X", "Z"),
    ("U3(0.25,0,0)", "Y", "X"),
    ("U3(0,0.125,0.375)", "Z", "X"),
])
def test_non_clifford_commuting_check_faults(gate, basis, error):
    library = build_jit_library(parse(f"""
        GADGET G {{
            R{basis} 0
            {error}_ERROR(0.1) 0
            {gate} 0
            M{basis} 0
            READOUT M0
        }}
    """))
    gadget = library.gadget_types[0]
    assert len(gadget.finished_checks) == 1
    assert len(gadget.errors) == 1
    assert list(gadget.errors[0].finished_checks) == [0]
    assert list(gadget.errors[0].base.readout_flips) == [0]
    assert gadget.errors[0].base.probability == pytest.approx(0.1)


def test_non_clifford_annotation_roundtrip_and_simulation_export(tmp_path):
    from deq.cli.jit import jit_compile_program_to_file
    from deq.transpiler.jit_annotate import annotate

    source = parse_file(str(REPO_ROOT / "documents/tutorial/examples/non-clifford/rotations.deq"))
    rendered = annotate(source)
    assert "T 0" in rendered
    assert "CHECK M0 FLIP" in rendered
    rebuilt = parse(rendered)
    original_library = build_jit_library(source)
    rebuilt_library = build_jit_library(rebuilt)
    for original, reconstructed in zip(original_library.gadget_types, rebuilt_library.gadget_types):
        assert original.finished_checks == reconstructed.finished_checks
        for error in [*original.errors, *reconstructed.errors]:
            error.base.ClearField("tag")
        assert original.errors == reconstructed.errors
    jit_compile_program_to_file(rebuilt_library, rebuilt, str(tmp_path / "run.deq.jit"), program="FourTExperiment")
    stim_text = (tmp_path / "run.stim").read_text()
    assert stim_text.splitlines().count("T 0") == 4
    assert "Z_ERROR(0.02) 0" in stim_text
    assert "CZ" not in stim_text


def test_build_jit_library_projects_library_from_artifacts() -> None:
    qfile = parse_file(str(REP_DEQ))
    artifacts = build_jit_library_artifacts(qfile)

    assert (
        build_jit_library(qfile).SerializeToString()
        == artifacts.jit_library.SerializeToString()
    )
    assert set(artifacts.gadget_artifacts_by_name) == {
        gadget.base.name for gadget in artifacts.jit_library.gadget_types
    }


def test_parallel_build_preserves_provenance() -> None:
    qfile = parse(
        """
        CODE C [[1,1,1]] { LOGICAL X0 Z0 }
        GADGET A {
            INPUT C 0
            LOSS_ERROR(0.1) 0
            X_ERROR(0.01) 0
            M 0
            OUTPUT C 0
        }
        GADGET B {
            INPUT C 0
            Z_ERROR(0.02) 0
            M 0
            OUTPUT C 0
        }
        """
    )

    sequential = build_jit_library_artifacts(qfile)
    parallel = build_jit_library_artifacts(qfile, jobs=2)

    assert (
        sequential.jit_library.SerializeToString()
        == parallel.jit_library.SerializeToString()
    )
    assert (
        sequential.gadget_artifacts_by_name.keys()
        == parallel.gadget_artifacts_by_name.keys()
    )
    for name, expected in sequential.gadget_artifacts_by_name.items():
        actual = parallel.gadget_artifacts_by_name[name]
        assert (
            expected.jit_type.SerializeToString()
            == actual.jit_type.SerializeToString()
        )
        assert expected.noise_error_origins == actual.noise_error_origins
        assert expected.declared_error_origins == actual.declared_error_origins
        assert expected.appended_error_origins == actual.appended_error_origins
        assert (
            expected.source_loss_body_boundaries == actual.source_loss_body_boundaries
        )


def test_build_library_respects_pinned_ids() -> None:
    source = """
    @PTYPE(7)
    CODE Rep [[3,1,1]] {
        LOGICAL X0*X1*X2 Z0*Z1*Z2
        STABILIZER Z0*Z1 Z1*Z2
    }

    @GTYPE(42)
    GADGET PrepareZ {
        R 0 1 2
        OUTPUT Rep 0 1 2
    }

    GADGET Trivial {
        R 0
        M 0
    }
    """
    library = build_jit_library(parse(source))
    by_name_port = {pt.base.name: pt.base.ptype for pt in library.port_types}
    by_name_gadget = {gt.base.name: gt.base.gtype for gt in library.gadget_types}
    assert by_name_port["Rep"] == 7
    assert by_name_gadget["PrepareZ"] == 42
    # Trivial is auto-assigned and must skip 42 if it had been produced
    # before it; here it's produced after PrepareZ, so it gets 1 (the
    # smallest unused id).
    assert by_name_gadget["Trivial"] == 1


def test_build_library_rejects_conflicting_pins() -> None:
    source = """
    @GTYPE(3)
    GADGET A { R 0 M 0 }

    @GTYPE(3)
    GADGET B { R 0 M 0 }
    """
    with pytest.raises(ValueError, match="conflicts with an earlier pin"):
        build_jit_library(parse(source))


def test_build_library_rejects_invalid_pin() -> None:
    source = """
    @GTYPE(0)
    GADGET A { R 0 M 0 }
    """
    with pytest.raises(ValueError, match="positive integer"):
        build_jit_library(parse(source))


@pytest.mark.parametrize(
    "source,action",
    [
        ("GADGET G { R 0 }", " ACTION { R 0 }"),
        ("GADGET G { R 0 } COMPOSE C { G }", " ACTION {}"),
        (
            "CODE Q [[1,1]] { LOGICAL X0 Z0 } GADGET G { INPUT Q 0 H 0 OUTPUT Q 0 }",
            " ACTION { INPUT Q 0 H 0 OUTPUT Q 0 }",
        ),
    ],
)
def test_action_matching_the_default_frames_compiles_identically(
    source: str, action: str
) -> None:
    from deq.cli.strip_tags import strip_jit_library

    contracted = build_jit_library(parse(source + action), jobs=1)
    plain = build_jit_library(parse(source), jobs=1)
    assert strip_jit_library(contracted)[0] == strip_jit_library(plain)[0]


def test_readout_auto_without_action_is_rejected() -> None:
    with pytest.raises(ValueError, match="GADGET 'G': READOUT AUTO requires ACTION"):
        build_jit_library(parse("GADGET G { M 0 REPEAT 1 { READOUT AUTO } }"), jobs=1)


@pytest.mark.parametrize("literal", ["1.5", "-1", "1e999", "18446744073709551616", '"2"', "true"])
def test_id_conversion_is_validated_by_the_builder(literal):
    source = parse(f"@GTYPE({literal}) GADGET G {{ R 0 M 0 }}")
    with pytest.raises(ValueError, match="positive integer fitting uint64"):
        build_jit_library(source, jobs=1)


@pytest.mark.parametrize("literal,expected", [("7.0", 7), ("4.2e1", 42), ("18446744073709551615", 2**64 - 1)])
def test_integer_valued_id_literals_convert_without_rounding(literal, expected):
    source = parse(f"@GTYPE({literal}) GADGET G {{ R 0 M 0 }}")
    library = build_jit_library(source, jobs=1)
    assert library.gadget_types[0].base.gtype == expected


def test_unfinished_check_drops_output_virtual_member() -> None:
    source = """
    CODE Rep [[3,1,1]] {
        LOGICAL X0*X1*X2 Z0*Z1*Z2
        STABILIZER Z0*Z1 Z1*Z2
    }

    GADGET MeasureZ {
        INPUT Rep 0 1 2
        M 0 1 2
        READOUT rec[-1] rec[-2] rec[-3]
    }
    """
    library = build_jit_library(parse(source))
    measure_z = next(gt for gt in library.gadget_types if gt.base.name == "MeasureZ")
    # MeasureZ: 2 input virtuals + 3 internal + 0 output virtuals.
    assert len(measure_z.unfinished_checks) == 0
    # Present measurements in finished checks should only reference
    # valid indices.
    assert len(measure_z.finished_checks) > 0


def test_compose_fan_out_consumes_all_dangling_outputs() -> None:
    """Multiple parallel sub-gadgets, each contributing a final OUTPUT wire.

    Without this regression test, the COMPOSE builder used to wire the
    output mock only to the *last* sub-gadget, so wires produced by
    earlier parallel sub-gadgets dangled and the JIT compiler hung.
    """
    source = """
    CODE Rep [[3,1,1]] {
        LOGICAL X0*X1*X2 Z0
        STABILIZER Z0*Z1 Z1*Z2
    }

    GADGET PrepareZ {
        R 0 1 2
        OUTPUT Rep 0 1 2
    }

    COMPOSE Dynamic1 {
        PrepareZ 0
        PrepareZ 1
        PrepareZ 2
        OUTPUT Rep 0
        OUTPUT Rep 1
        OUTPUT Rep 2
    }
    """
    library = build_jit_library(parse(source))
    dynamic1 = next(gt for gt in library.gadget_types if gt.base.name == "Dynamic1")
    assert len(dynamic1.base.outputs) == 3


def test_compose_merges_loss_models_across_internal_ports() -> None:
    source = """
    CODE C [[1,1,1]] { LOGICAL X0 Z0 }

    GADGET A {
        INPUT C 0
        LOSS_ERROR(0.1) 0
        H 0
        OUTPUT C 0
    }

    GADGET B {
        INPUT C 0
        H 0
        LOSS_ERROR(0.2) 0
        M 0
        OUTPUT C 0
    }

    COMPOSE Chain {
        INPUT C 0
        A 0
        B 0
        OUTPUT C 0
    }
    """

    library = build_jit_library(parse(source))
    chain = next(gt for gt in library.gadget_types if gt.base.name == "Chain")

    assert chain.base.HasField("loss_model")
    assert len(chain.errors) == 1
    loss_model = chain.base.loss_model
    assert [loss.probability for loss in loss_model.losses] == [0.1, 0.2]
    assert list(loss_model.losses[0].child_losses) == [1]
    assert list(loss_model.losses[1].loss_measurements) == [0]
    assert len(loss_model.input_losses) == 1
    assert list(loss_model.input_losses[0].child_losses) == [0]

    for loss in loss_model.losses:
        for error_index in [*loss.source_errors, *loss.continuation_errors]:
            assert error_index < len(chain.errors)
    for input_loss in loss_model.input_losses:
        for error_index in input_loss.continuation_errors:
            assert error_index < len(chain.errors)


def test_compose_folds_internal_input_herald_onto_upstream_loss() -> None:
    source = """
    CODE C [[1,1,1]] { LOGICAL X0 Z0 }

    GADGET A {
        INPUT C 0
        LOSS_ERROR(0.1) 0
        OUTPUT C 0
    }

    GADGET B {
        INPUT C 0
        M 0
        OUTPUT C 0
    }

    COMPOSE Chain {
        INPUT C 0
        A 0
        B 0
        OUTPUT C 0
    }
    """

    library = build_jit_library(parse(source))
    chain = next(gt for gt in library.gadget_types if gt.base.name == "Chain")
    loss_model = chain.base.loss_model

    assert len(loss_model.losses) == 1
    assert list(loss_model.losses[0].loss_measurements) == [0]
    assert not loss_model.losses[0].child_losses


def test_nested_compose_preserves_loss_through_external_output() -> None:
    source = """
    CODE C [[1,1,1]] { LOGICAL X0 Z0 }

    GADGET A {
        INPUT C 0
        LOSS_ERROR(0.1) 0
        H 0
        OUTPUT C 0
    }

    GADGET B {
        INPUT C 0
        H 0
        OUTPUT C 0
    }

    COMPOSE Inner {
        INPUT C 0
        A 0
        B 0
        OUTPUT C 0
    }

    COMPOSE Outer {
        INPUT C 0
        Inner 0
        OUTPUT C 0
    }
    """

    library = build_jit_library(parse(source))
    by_name = {gadget.base.name: gadget for gadget in library.gadget_types}

    for name in ("Inner", "Outer"):
        gadget = by_name[name]
        assert gadget.base.HasField("loss_model")
        loss_model = gadget.base.loss_model
        assert len(loss_model.losses) == 1
        assert list(loss_model.losses[0].child_output_qubits) == [0]
        assert len(loss_model.input_losses) == 1
        assert list(loss_model.input_losses[0].child_losses) == [0]
        for error_index in [
            *loss_model.losses[0].source_errors,
            *loss_model.losses[0].continuation_errors,
            *loss_model.input_losses[0].continuation_errors,
        ]:
            assert error_index < len(gadget.errors)


def test_compose_merges_declared_loss_models() -> None:
    source = """
    CODE C [[1,1,1]] { LOGICAL X0 Z0 }

    GADGET A {
        INPUT C 0
        OUTPUT C 0
        ERROR(0) LX0
        LOSS(0.1) SE0 CE0 OUT0.L0
        LOSS(IN0.L0) CE0 L0
    }

    GADGET B {
        INPUT C 0
        M 0
        OUTPUT C 0
        ERROR(0) LZ0
        LOSS(0.2) SE0 M0
        LOSS(IN0.L0) CE0 L0 M0
    }

    COMPOSE Chain {
        INPUT C 0
        A 0
        B 0
        OUTPUT C 0
    }
    """

    library = build_jit_library(parse(source))
    chain = next(gt for gt in library.gadget_types if gt.base.name == "Chain")
    loss_model = chain.base.loss_model

    assert [loss.probability for loss in loss_model.losses] == [0.1, 0.2]
    assert list(loss_model.losses[0].child_losses) == [1]
    assert list(loss_model.losses[0].loss_measurements) == [0]
    assert list(loss_model.losses[1].loss_measurements) == [0]
    assert list(loss_model.input_losses[0].child_losses) == [0]


def test_compose_loss_model_maps_multi_port_physical_slots() -> None:
    source = """
    CODE C [[2,2,1]] {
        LOGICAL X0 Z0
        LOGICAL X1 Z1
    }

    GADGET A {
        INPUT C 0 1
        INPUT C 2 3
        OUTPUT C 0 1
        OUTPUT C 2 3
        ERROR(0) LX0
        LOSS(IN1.L1) CE0 OUT1.L0
    }

    COMPOSE Chain {
        INPUT C 0
        INPUT C 1
        A 0 1
        OUTPUT C 0
        OUTPUT C 1
    }
    """

    library = build_jit_library(parse(source))
    chain = next(gt for gt in library.gadget_types if gt.base.name == "Chain")
    loss_model = chain.base.loss_model

    assert len(loss_model.input_losses) == 4
    assert loss_model.input_losses[0].SerializeToString() == b""
    assert loss_model.input_losses[1].SerializeToString() == b""
    assert loss_model.input_losses[2].SerializeToString() == b""
    assert list(loss_model.input_losses[3].continuation_errors) == [0]
    assert list(loss_model.input_losses[3].child_output_qubits) == [2]


def test_compose_drops_loss_generator_whose_merged_footprint_is_empty() -> None:
    source = """
    CODE C [[1,1,1]] { LOGICAL X0 Z0 }

    GADGET A {
        INPUT C 0
        OUTPUT C 0
        ERROR(0) LX0
        LOSS(0.1) SE0 CE0 OUT0.L0
    }

    GADGET B {
        INPUT C 0
        R 0
        OUTPUT C 0
    }

    COMPOSE Chain {
        INPUT C 0
        A 0
        B 0
        OUTPUT C 0
    }
    """

    library = build_jit_library(parse(source))
    chain = next(gt for gt in library.gadget_types if gt.base.name == "Chain")

    assert not chain.errors
    (loss,) = chain.base.loss_model.losses
    assert not loss.source_errors
    assert not loss.continuation_errors


def test_composed_loss_model_survives_jit_compile_and_canonicalize() -> None:
    source = """
    CODE C [[1,1,1]] { LOGICAL X0 Z0 }

    GADGET A {
        R 0
        LOSS_ERROR(0.1) 0
        H 0
        OUTPUT C 0
    }

    GADGET B {
        INPUT C 0
        H 0
        LOSS_ERROR(0.2) 0
        M 0
        OUTPUT C 0
    }

    GADGET Measure {
        INPUT C 0
        M 0
    }

    COMPOSE Chain {
        A 0
        B 0
        OUTPUT C 0
    }

    PROGRAM Run {
        Chain 0
        Measure 0
    }
    """

    qfile = parse(source)
    jit_library = build_jit_library(qfile)
    program = next(
        definition
        for definition in qfile.definitions
        if isinstance(definition, ProgramDefinition)
    )
    compiled, _ = compile_program_for_jit(jit_library, program)
    jit_library.program.extend(instruction for instruction, _ in compiled)

    deq_bin = static_jit_compiler(jit_library)
    chain_gtype = next(
        gadget.base.gtype
        for gadget in jit_library.gadget_types
        if gadget.base.name == "Chain"
    )
    compiled_chain = next(
        gadget for gadget in deq_bin.gadget_types if gadget.gtype == chain_gtype
    )
    assert compiled_chain.HasField("loss_model")

    canonical = canonicalize(deq_bin)
    assert canonical.gadget_type.HasField("loss_model")
    assert [
        loss.probability for loss in canonical.gadget_type.loss_model.losses
    ] == [0.1, 0.2]


def test_compose_rejects_duplicate_output_wire() -> None:
    """A COMPOSE that binds the same wire to multiple OUTPUT ports must
    raise a structured ``ValueError`` rather than panicking inside the
    Rust JIT compiler. Regression test for the duplicate-OUTPUT panic in
    ``deq_runtime/src/jit/jit_compiler.rs``.
    """
    source = """
    CODE Rep [[3,1,1]] {
        LOGICAL X0*X1*X2 Z0
        STABILIZER Z0*Z1 Z1*Z2
    }

    GADGET Id {
        INPUT Rep 0 1 2
        OUTPUT Rep 0 1 2
    }

    GADGET PrepareZ {
        R 0 1 2
        OUTPUT Rep 0 1 2
    }

    COMPOSE Chain {
        INPUT Rep 0
        Id 0
        OUTPUT Rep 0
        OUTPUT Rep 0
    }
    """
    with pytest.raises(ValueError) as exc_info:
        build_jit_library(parse(source))
    msg = str(exc_info.value)
    assert "COMPOSE 'Chain'" in msg
    assert "OUTPUT" in msg
    assert "wire 0" in msg


def test_compose_rejects_duplicate_input_wire() -> None:
    """A COMPOSE that binds the same wire to multiple INPUT ports must
    raise a structured ``ValueError``.
    """
    source = """
    CODE Rep [[3,1,1]] {
        LOGICAL X0*X1*X2 Z0
        STABILIZER Z0*Z1 Z1*Z2
    }

    GADGET Id {
        INPUT Rep 0 1 2
        OUTPUT Rep 0 1 2
    }

    COMPOSE Chain {
        INPUT Rep 0
        INPUT Rep 0
        Id 0
        OUTPUT Rep 0
    }
    """
    with pytest.raises(ValueError) as exc_info:
        build_jit_library(parse(source))
    msg = str(exc_info.value)
    assert "COMPOSE 'Chain'" in msg
    assert "INPUT" in msg
    assert "wire 0" in msg


def test_compose_rejects_dangling_outputs() -> None:
    source = """
    CODE Rep [[3,1,1]] {
        LOGICAL X0*X1*X2 Z0
        STABILIZER Z0*Z1 Z1*Z2
    }

    GADGET PrepareZ {
        R 0 1 2
        OUTPUT Rep 0 1 2
    }

    COMPOSE Dangling {
        PrepareZ 0
        PrepareZ 1
    }
    """
    with pytest.raises(ValueError) as exc_info:
        build_jit_library(parse(source))
    msg = str(exc_info.value)
    assert "COMPOSE 'Dangling'" in msg
    assert "Dangling wires" in msg
    assert "wire 0" in msg
    assert "wire 1" in msg


def test_compose_rejects_output_for_consumed_wire() -> None:
    source = """
    CODE Rep [[3,1,1]] {
        LOGICAL X0*X1*X2 Z0
        STABILIZER Z0*Z1 Z1*Z2
    }

    GADGET PrepareZ {
        R 0 1 2
        OUTPUT Rep 0 1 2
    }

    GADGET MeasureZ {
        INPUT Rep 0 1 2
        M 0 1 2
        READOUT rec[-1]
    }

    COMPOSE Closed {
        PrepareZ 0
        MeasureZ 0
        OUTPUT Rep 0
    }
    """
    with pytest.raises(ValueError) as exc_info:
        build_jit_library(parse(source))
    msg = str(exc_info.value)
    assert "COMPOSE 'Closed'" in msg
    assert "Declared OUTPUT wires" in msg
    assert "wire 0" in msg


def test_compose_rejects_dangling_input_overwritten_by_gadget() -> None:
    """Regression test for the dangling-INPUT hang (issue #67).

    A COMPOSE that takes an INPUT wire which is then immediately
    overwritten by a sub-gadget that does not consume it must be
    rejected with a clear error.  Without this validation the JIT
    compiler used to block forever inside ``static_jit_compile`` waiting
    for a consumer of the input mock's output port (uninterruptible by
    Ctrl+C — a single-line bad input produced an unkillable hang).
    """
    source = """
    CODE Rep [[3,1,1]] {
        LOGICAL X0*X1*X2 Z0
        STABILIZER Z0*Z1 Z1*Z2
    }

    GADGET G {
        OUTPUT Rep 0 1 2
    }

    COMPOSE C {
        INPUT Rep 0
        G 0
        OUTPUT Rep 0
    }
    """
    with pytest.raises(ValueError) as exc_info:
        build_jit_library(parse(source))
    msg = str(exc_info.value)
    assert "COMPOSE 'C'" in msg
    assert "Dangling wires" in msg
    assert "COMPOSE INPUT" in msg
    assert "wire 0" in msg


def test_compose_rejects_shortcut_with_too_many_targets() -> None:
    source = """
    CODE Rep [[3,1,1]] {
        LOGICAL X0*X1*X2 Z0
        STABILIZER Z0*Z1 Z1*Z2
    }

    GADGET PrepareZ {
        R 0 1 2
        OUTPUT Rep 0 1 2
    }

    COMPOSE TooMany {
        PrepareZ 0 1 2
        OUTPUT Rep 0
    }
    """
    with pytest.raises(ValueError) as exc_info:
        build_jit_library(parse(source))
    msg = str(exc_info.value)
    assert "COMPOSE 'TooMany'" in msg
    assert "'PrepareZ' has 3 target(s)" in msg
    assert "0 INPUT port(s) and 1 OUTPUT port(s)" in msg
    assert "exactly 1 target(s)" in msg


def test_compose_rejects_shortcut_with_too_few_targets() -> None:
    source = """
    CODE Rep [[3,1,1]] {
        LOGICAL X0*X1*X2 Z0
        STABILIZER Z0*Z1 Z1*Z2
    }

    GADGET TransversalCNOT {
        INPUT Rep 0 1 2
        INPUT Rep 3 4 5
        CX 0 3 1 4 2 5
        OUTPUT Rep 0 1 2
        OUTPUT Rep 3 4 5
    }

    GADGET PrepareZ {
        R 0 1 2
        OUTPUT Rep 0 1 2
    }

    COMPOSE TooFew {
        PrepareZ 0
        PrepareZ 1
        TransversalCNOT 0
        OUTPUT Rep 0
        OUTPUT Rep 1
    }
    """
    with pytest.raises(ValueError) as exc_info:
        build_jit_library(parse(source))
    msg = str(exc_info.value)
    assert "COMPOSE 'TooFew'" in msg
    assert "'TransversalCNOT' has 1 target(s)" in msg
    assert "exactly 2 target(s)" in msg


def test_compose_rejects_explicit_application_with_wrong_port_count() -> None:
    source = """
    CODE Rep [[3,1,1]] {
        LOGICAL X0*X1*X2 Z0
        STABILIZER Z0*Z1 Z1*Z2
    }

    GADGET PrepareZ {
        R 0 1 2
        OUTPUT Rep 0 1 2
    }

    COMPOSE WrongOut {
        PrepareZ OUT(0 1)
        OUTPUT Rep 0
    }
    """
    with pytest.raises(ValueError) as exc_info:
        build_jit_library(parse(source))
    msg = str(exc_info.value)
    assert "COMPOSE 'WrongOut'" in msg
    assert "'PrepareZ'" in msg
    assert "0 IN wire(s) and 2 OUT wire(s)" in msg
    assert "0 INPUT port(s) and 1 OUTPUT port(s)" in msg


def test_library_is_serialisable() -> None:
    qfile = parse_file(str(REP_DEQ))
    library = build_jit_library(qfile)
    payload = library.SerializeToString()
    round_trip = jit_pb.JitLibrary()
    round_trip.ParseFromString(payload)
    assert len(round_trip.gadget_types) == len(library.gadget_types)
    assert len(round_trip.port_types) == len(library.port_types)


def test_readouts_use_real_measurement_indices() -> None:
    source = """
    CODE Rep [[3,1,1]] {
        LOGICAL X0*X1*X2 Z0*Z1*Z2
        STABILIZER Z0*Z1 Z1*Z2
    }

    GADGET MeasureZ {
        INPUT Rep 0 1 2
        M 0 1 2
        READOUT rec[-1] rec[-2] rec[-3]
    }
    """
    library = build_jit_library(parse(source))
    measure_z = next(gt for gt in library.gadget_types if gt.base.name == "MeasureZ")
    assert len(measure_z.base.readouts) == 1
    readout = measure_z.base.readouts[0]
    # 3 real measurements, indices 0/1/2 in the real-measurement space
    # (input virtuals are *not* counted here).
    assert sorted(readout.measurement_indices) == [0, 1, 2]
    # readout_propagation shape: |readouts| x (|input_observables|+1).
    # One input port with 1 logical → 2 input observables → cols=3.
    prop = measure_z.base.readout_propagation
    assert prop.rows == 1
    # Unified frame: 2*k + (n-k) = 4 input observables → cols=5.
    assert prop.cols == 5
    # Walking the LX representative (col 0) → recorded at partner col 1 (LZ).
    assert sorted(zip(prop.i, prop.j)) == [(0, 1)]


def test_readouts_flip_sets_affine_column() -> None:
    source = """
    CODE Rep [[3,1,1]] {
        LOGICAL X0*X1*X2 Z0*Z1*Z2
        STABILIZER Z0*Z1 Z1*Z2
    }

    GADGET MeasureZFlip {
        INPUT Rep 0 1 2
        M 0 1 2
        READOUT rec[-1] rec[-2] rec[-3] FLIP
    }
    """
    library = build_jit_library(parse(source))
    gadget = next(gt for gt in library.gadget_types if gt.base.name == "MeasureZFlip")
    prop = gadget.base.readout_propagation
    # Implicit walk of the LX representative anticommutes with `M 0 1 2`,
    # which flips the LZ observable's bit (partner of col 0 → col 1).
    # Plus the affine/constant column (index = num_input_observables = 2)
    # set by FLIP.
    # Affine/constant column is at index num_input_observables = 4.
    nonzeros = sorted(zip(prop.i, prop.j))
    assert nonzeros == [(0, 1), (0, 4)]


def test_readouts_xor_duplicate_measurements() -> None:
    source = """
    GADGET G {
        M 0 1
        READOUT rec[-1] rec[-1] rec[-2]
    }
    """
    library = build_jit_library(parse(source))
    (gadget,) = library.gadget_types
    (readout,) = gadget.base.readouts
    # rec[-1] appears twice → cancels in GF(2). Only rec[-2] (index 0)
    # remains.
    assert list(readout.measurement_indices) == [0]


def test_readouts_reject_input_virtual_reference() -> None:
    source = """
    CODE Rep [[3,1,1]] {
        LOGICAL X0*X1*X2 Z0*Z1*Z2
        STABILIZER Z0*Z1 Z1*Z2
    }

    GADGET Bad {
        INPUT Rep 0 1 2
        M 0
        READOUT rec[-3]
    }
    """
    with pytest.raises(ValueError) as exc_info:
        build_jit_library(parse(source))
    message = str(exc_info.value)
    assert "GADGET 'Bad'" in message
    assert "READOUT rec[-3]" in message
    assert "rec[-3]" in message
    assert "input-virtual" in message


def test_readouts_reject_output_virtual_reference() -> None:
    source = """
    CODE Rep [[3,1,1]] {
        LOGICAL X0*X1*X2 Z0*Z1*Z2
        STABILIZER Z0*Z1 Z1*Z2
    }

    GADGET Bad {
        M 0
        OUTPUT Rep 0 1 2
        READOUT rec[-1]
    }
    """
    with pytest.raises(ValueError) as exc_info:
        build_jit_library(parse(source))
    message = str(exc_info.value)
    assert "GADGET 'Bad'" in message
    assert "READOUT rec[-1]" in message
    assert "output-virtual" in message


def test_logical_correction_shape_matches_observables_and_readouts() -> None:
    source = """
    CODE Rep [[3,1,1]] {
        LOGICAL X0*X1*X2 Z0*Z1*Z2
        STABILIZER Z0*Z1 Z1*Z2
    }

    GADGET MeasureZ {
        INPUT Rep 0 1 2
        M 0 1 2
        READOUT rec[-1] rec[-2] rec[-3]
    }
    """
    library = build_jit_library(parse(source))
    gadget = next(gt for gt in library.gadget_types if gt.base.name == "MeasureZ")
    cc = gadget.base.logical_correction
    # No outputs → 0 rows; 1 readout → 1 col.
    assert cc.rows == 0
    assert cc.cols == 1


def test_no_readouts_yields_zero_by_one_propagation() -> None:
    source = """
    CODE Rep [[3,1,1]] {
        LOGICAL X0*X1*X2 Z0*Z1*Z2
        STABILIZER Z0*Z1 Z1*Z2
    }

    GADGET PrepareZ {
        R 0 1 2
        OUTPUT Rep 0 1 2
    }
    """
    library = build_jit_library(parse(source))
    (gadget,) = library.gadget_types
    assert len(gadget.base.readouts) == 0
    prop = gadget.base.readout_propagation
    # Zero readouts → zero rows; cols = num_input_observables + 1 = 0+1.
    assert prop.rows == 0
    assert prop.cols == 1


def test_logical_frame_default_observable_count() -> None:
    source = """
    CODE Rep [[3,1,1]] {
        LOGICAL X0*X1*X2 Z0*Z1*Z2
        STABILIZER Z0*Z1 Z1*Z2
    }
    """
    library = build_jit_library(parse(source))
    (port,) = library.port_types
    # Unified frame: 2*k + (n-k) = 2*1 + 2 = 4 observables.
    assert len(port.base.observables) == 4


# ---------------------------------------------------------------------------
# ERROR statements
# ---------------------------------------------------------------------------


def _gadget_with_errors(body: str) -> object:
    source = f"""
    CODE Rep [[3,1,1]] {{
        LOGICAL X0*X1*X2 Z0*Z1*Z2
        STABILIZER Z0*Z1 Z1*Z2
    }}

    GADGET G {{
        INPUT Rep 0 1 2
        M 0 1
        READOUT rec[-1]
        READOUT rec[-2]
        {body}
        OUTPUT Rep 0 1 2
    }}
    """
    library = build_jit_library(parse(source))
    (gadget,) = library.gadget_types
    return gadget


def test_error_with_check_readout_and_logical_targets() -> None:
    gadget = _gadget_with_errors("ERROR(0.001) C0 LX0 R1")
    (err,) = gadget.errors
    assert err.base.probability == pytest.approx(0.001)
    # Two finished checks come from input stabilizers; C0 is finished.
    assert list(err.finished_checks) == [0]
    assert list(err.unfinished_checks) == []
    # LX0 is an X-type error → anticommutes with Z observable → Z column = 1.
    assert list(err.base.residual) == [1]
    assert list(err.base.readout_flips) == [1]
    assert "ERROR(0.001) C0 LX0 R1" in err.base.tag


def test_error_C_index_routes_to_unfinished() -> None:
    gadget = _gadget_with_errors("ERROR(0.5) C2")
    (err,) = gadget.errors
    num_finished = len(gadget.finished_checks)
    num_unfinished = len(gadget.unfinished_checks)
    assert num_finished + num_unfinished >= 3
    # C2 should land in unfinished if there are <=2 finished checks.
    if num_finished <= 2:
        assert list(err.finished_checks) == []
        assert list(err.unfinished_checks) == [2 - num_finished]
    else:
        assert list(err.finished_checks) == [2]


def test_error_LY_flips_both_residual_columns() -> None:
    gadget = _gadget_with_errors("ERROR(0.01) LY0")
    (err,) = gadget.errors
    # LY0 → residual indices 0 and 1.
    assert list(err.base.residual) == [0, 1]


def test_error_xor_dedup_cancels_repeated_targets() -> None:
    gadget = _gadget_with_errors("ERROR(0.1) C0 C0 LX0 LX0 R0 R0")
    (err,) = gadget.errors
    assert list(err.finished_checks) == []
    assert list(err.base.residual) == []
    assert list(err.base.readout_flips) == []


def test_error_check_index_out_of_range() -> None:
    with pytest.raises(ValueError, match="check target C99 is out of range"):
        _gadget_with_errors("ERROR(0.001) C99")


def test_error_readout_index_out_of_range() -> None:
    with pytest.raises(ValueError, match="readout target R5 is out of range"):
        _gadget_with_errors("ERROR(0.001) R5")


def test_error_observable_out_of_range() -> None:
    with pytest.raises(ValueError, match="observable LX9 is out of range"):
        _gadget_with_errors("ERROR(0.001) LX9")


def test_error_logical_target_works() -> None:
    gadget = _gadget_with_errors("ERROR(0.001) LX0")
    (err,) = gadget.errors
    # LX0 → flips LZ0 → column 1
    assert list(err.base.residual) == [1]


def test_error_lz_target_works() -> None:
    gadget = _gadget_with_errors("ERROR(0.001) LZ0")
    (err,) = gadget.errors
    # LZ0 flips the X observable → stored at X column = 0.
    assert list(err.base.residual) == [0]


def test_error_probability_out_of_range_is_rejected() -> None:
    with pytest.raises(SyntaxError, match=r"probability must be in \[0, 1\]"):
        _gadget_with_errors("ERROR(1.5) C0")


def test_no_error_statements_yields_empty_errors_list() -> None:
    gadget = _gadget_with_errors("")
    assert list(gadget.errors) == []


def test_multiple_error_statements_emit_multiple_rows() -> None:
    gadget = _gadget_with_errors("ERROR(0.001) C0\n        ERROR(0.002) R0 LZ0")
    assert len(gadget.errors) == 2
    assert gadget.errors[0].base.probability == pytest.approx(0.001)
    assert gadget.errors[1].base.probability == pytest.approx(0.002)
    assert list(gadget.errors[1].base.readout_flips) == [0]
    # LZ0 is a Z-type error → anticommutes with X observable → X column = 0.
    assert list(gadget.errors[1].base.residual) == [0]


def test_declared_and_noise_errors_follow_source_order() -> None:
    gadget = _gadget_with_errors(
        "Z_ERROR(0.001) 0\n        ERROR(0.002) LX0"
    )

    assert [error.base.probability for error in gadget.errors] == pytest.approx(
        [0.001, 0.002]
    )


def test_compose_gtype_pinned() -> None:
    source = """
    CODE Rep [[3,1,1]] {
        LOGICAL X0*X1*X2 Z0*Z1*Z2
        STABILIZER Z0*Z1 Z1*Z2
    }

    GADGET Syndrome {
        INPUT Rep 0 2 4
        R 1 3
        CX 0 1 2 3
        CX 2 1 4 3
        M 1 3
        OUTPUT Rep 0 2 4
    }

    @GTYPE(10)
    COMPOSE FTSyndrome {
        INPUT Rep 0
        REPEAT 3 {
            Syndrome 0
        }
        OUTPUT Rep 0
    }
    """
    library = build_jit_library(parse(source))
    by_name = {gt.base.name: gt.base.gtype for gt in library.gadget_types}
    assert by_name["FTSyndrome"] == 10
    assert by_name["Syndrome"] == 1


def test_compose_gtype_pin_conflicts_with_gadget_pin() -> None:
    source = """
    CODE Rep [[3,1,1]] {
        LOGICAL X0*X1*X2 Z0*Z1*Z2
        STABILIZER Z0*Z1 Z1*Z2
    }

    @GTYPE(5)
    GADGET Syndrome {
        INPUT Rep 0 2 4
        R 1 3
        CX 0 1 2 3
        CX 2 1 4 3
        M 1 3
        OUTPUT Rep 0 2 4
    }

    @GTYPE(5)
    COMPOSE FTSyndrome {
        INPUT Rep 0
        Syndrome 0
        OUTPUT Rep 0
    }
    """
    with pytest.raises(ValueError, match="conflicts with an earlier pin"):
        build_jit_library(parse(source))


def test_compose_rejects_non_gtype_decorator() -> None:
    source = """
    CODE Rep [[3,1,1]] {
        LOGICAL X0*X1*X2 Z0*Z1*Z2
        STABILIZER Z0*Z1 Z1*Z2
    }

    GADGET Syndrome {
        INPUT Rep 0 2 4
        R 1 3
        CX 0 1 2 3
        CX 2 1 4 3
        M 1 3
        OUTPUT Rep 0 2 4
    }

    @CHECKS("manual")
    COMPOSE FTSyndrome {
        INPUT Rep 0
        Syndrome 0
        OUTPUT Rep 0
    }
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(
            ValueError, match="only @GTYPE, @PRIVATE, @METADATA and @METADATA_OVERRIDE are supported"
        ):
            build_jit_library(parse(source))


def test_compose_auto_gtype_skips_pinned_ids() -> None:
    source = """
    CODE Rep [[3,1,1]] {
        LOGICAL X0*X1*X2 Z0*Z1*Z2
        STABILIZER Z0*Z1 Z1*Z2
    }

    @GTYPE(2)
    GADGET Syndrome {
        INPUT Rep 0 2 4
        R 1 3
        CX 0 1 2 3
        CX 2 1 4 3
        M 1 3
        OUTPUT Rep 0 2 4
    }

    @GTYPE(1)
    COMPOSE FTSyndrome {
        INPUT Rep 0
        Syndrome 0
        OUTPUT Rep 0
    }

    COMPOSE FTSyndrome2 {
        INPUT Rep 0
        Syndrome 0
        OUTPUT Rep 0
    }
    """
    library = build_jit_library(parse(source))
    by_name = {gt.base.name: gt.base.gtype for gt in library.gadget_types}
    assert by_name["Syndrome"] == 2
    assert by_name["FTSyndrome"] == 1
    # Auto-assigned must skip 1 and 2 (both taken).
    assert by_name["FTSyndrome2"] == 3


def test_error_statement_inside_repeat_block_is_expanded() -> None:
    source = """
    CODE Rep [[3,1,1]] {
        LOGICAL X0*X1*X2 Z0*Z1*Z2
        STABILIZER Z0*Z1 Z1*Z2
    }

    GADGET G {
        INPUT Rep 0 1 2
        REPEAT 3 {
            ERROR(0.001) C0
        }
        OUTPUT Rep 0 1 2
    }
    """
    library = build_jit_library(parse(source))
    (gadget,) = library.gadget_types
    assert len(gadget.errors) == 3


# ---------------------------------------------------------------------------
# Unrecognized decorator warnings
# ---------------------------------------------------------------------------


def test_unrecognized_gadget_decorator_warns() -> None:
    source = """
    CODE C [[1,1]] { LOGICAL X0 Z0 }
    @METACHECKS("false")
    GADGET G {
        R 0
        OUTPUT C 0
    }
    """
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        build_jit_library(parse(source))
    decorator_warnings = [
        x for x in w if "unrecognized decorator @METACHECKS" in str(x.message)
    ]
    assert len(decorator_warnings) == 1


def test_unrecognized_compose_decorator_raises() -> None:
    source = """
    CODE C [[1,1]] { LOGICAL X0 Z0 }
    GADGET Prep { R 0\n OUTPUT C 0 }
    GADGET Meas { INPUT C 0\n M 0\n READOUT rec[-1] }
    @FOO("bar")
    COMPOSE Foo { Prep 0\n Meas 0 }
    PROGRAM P { Foo 0\n ASSERT_EQ rec[-1] 0 }
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(
            ValueError, match="only @GTYPE, @PRIVATE, @METADATA and @METADATA_OVERRIDE are supported"
        ):
            build_jit_library(parse(source))


def test_supported_compose_decorators_do_not_warn() -> None:
    source = """
    CODE C [[1,1]] { LOGICAL X0 Z0 }
    GADGET Prep { R 0\n OUTPUT C 0 }
    @GTYPE(7)
    @PRIVATE
    @METADATA(note="kept")
    COMPOSE Foo { Prep 0\n OUTPUT C 0 }
    """
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        build_jit_library(parse(source))


# ---------------------------------------------------------------------------
# Conditional correction (CONDITIONAL statement)
# ---------------------------------------------------------------------------


def test_conditional_lx_flips_lz() -> None:
    """CONDITIONAL R0 LX0 should set logical_correction[1, 0] = 1."""
    source = """
    CODE Rep [[3,1,1]] {
        LOGICAL X0*X1*X2 Z0*Z1*Z2
        STABILIZER Z0*Z1 Z1*Z2
    }
    GADGET G {
        INPUT Rep 0 1 2
        M 3
        READOUT rec[-1]
        OUTPUT Rep 0 1 2
        CONDITIONAL R0 LX0
    }
    """
    library = build_jit_library(parse(source))
    gadget = next(gt for gt in library.gadget_types if gt.base.name == "G")
    cc = gadget.base.logical_correction
    assert cc.rows == 4  # unified frame: 2*k + (n-k) = 2+2 = 4
    assert cc.cols == 1  # 1 readout
    entries = set(zip(cc.i, cc.j))
    # LX0 flips LZ0 → row 1, col 0
    assert entries == {(1, 0)}


# ---------------------------------------------------------------------------
# COMPOSE with multi-port non-linear wiring (regression)
# ---------------------------------------------------------------------------


CODE422_DEQ = REPO_ROOT / "tests" / "circuit" / "fixtures" / "code422.deq"


def test_compose_multi_port_non_linear_wiring() -> None:
    """COMPOSE where wires fan out to different gadgets must not panic.

    Previously, all connectors pointed at the immediately preceding
    gadget (``prev``), causing an index-out-of-bounds panic in the
    Rust JIT compiler when non-adjacent gadgets needed connecting.
    """
    library = build_jit_library(parse_file(str(CODE422_DEQ)))
    by_name = {gt.base.name: gt for gt in library.gadget_types}
    composed = by_name["NontrivialIdentity"]
    # The identity should have 2 input ports and 2 output ports.
    assert len(composed.base.inputs) == 2
    assert len(composed.base.outputs) == 2
    # Each unfinished check should reference per-port stabilizer indices.
    for check in composed.unfinished_checks:
        for m in check.measurements:
            if m.HasField("input_port"):
                assert m.measurement_index < 2, (
                    f"measurement_index {m.measurement_index} out of range "
                    f"for port {m.input_port} (Code422 has 2 stabilizers)"
                )


def test_conditional_lz_flips_lx() -> None:
    """CONDITIONAL R0 LZ0 should set logical_correction[0, 0] = 1."""
    source = """
    CODE Rep [[3,1,1]] {
        LOGICAL X0*X1*X2 Z0*Z1*Z2
        STABILIZER Z0*Z1 Z1*Z2
    }
    GADGET G {
        INPUT Rep 0 1 2
        M 3
        READOUT rec[-1]
        OUTPUT Rep 0 1 2
        CONDITIONAL R0 LZ0
    }
    """
    library = build_jit_library(parse(source))
    gadget = next(gt for gt in library.gadget_types if gt.base.name == "G")
    cc = gadget.base.logical_correction
    entries = set(zip(cc.i, cc.j))
    # LZ0 flips LX0 → row 0, col 0
    assert entries == {(0, 0)}


def test_conditional_ly_flips_both() -> None:
    """CONDITIONAL R0 LY0 should flip both LX0 and LZ0."""
    source = """
    CODE Rep [[3,1,1]] {
        LOGICAL X0*X1*X2 Z0*Z1*Z2
        STABILIZER Z0*Z1 Z1*Z2
    }
    GADGET G {
        INPUT Rep 0 1 2
        M 3
        READOUT rec[-1]
        OUTPUT Rep 0 1 2
        CONDITIONAL R0 LY0
    }
    """
    library = build_jit_library(parse(source))
    gadget = next(gt for gt in library.gadget_types if gt.base.name == "G")
    cc = gadget.base.logical_correction
    entries = set(zip(cc.i, cc.j))
    assert entries == {(0, 0), (1, 0)}


def test_conditional_multiple_targets() -> None:
    """CONDITIONAL R0 LX0 LZ0 should flip both anti-commuting partners."""
    source = """
    CODE Rep [[3,1,1]] {
        LOGICAL X0*X1*X2 Z0*Z1*Z2
        STABILIZER Z0*Z1 Z1*Z2
    }
    GADGET G {
        INPUT Rep 0 1 2
        M 3
        READOUT rec[-1]
        OUTPUT Rep 0 1 2
        CONDITIONAL R0 LX0 LZ0
    }
    """
    library = build_jit_library(parse(source))
    gadget = next(gt for gt in library.gadget_types if gt.base.name == "G")
    cc = gadget.base.logical_correction
    entries = set(zip(cc.i, cc.j))
    # LX0 → flips LZ0 (row 1), LZ0 → flips LX0 (row 0)
    assert entries == {(0, 0), (1, 0)}


def test_conditional_no_statement_empty_matrix() -> None:
    """Without CONDITIONAL, matrix should be empty."""
    source = """
    CODE Rep [[3,1,1]] {
        LOGICAL X0*X1*X2 Z0*Z1*Z2
        STABILIZER Z0*Z1 Z1*Z2
    }
    GADGET G {
        INPUT Rep 0 1 2
        M 3
        READOUT rec[-1]
        OUTPUT Rep 0 1 2
    }
    """
    library = build_jit_library(parse(source))
    gadget = next(gt for gt in library.gadget_types if gt.base.name == "G")
    cc = gadget.base.logical_correction
    assert cc.rows == 4
    assert cc.cols == 1
    assert len(cc.i) == 0
    assert len(cc.j) == 0


def test_conditional_invalid_readout_index() -> None:
    """Readout index out of range should raise ValueError."""
    source = """
    CODE Rep [[3,1,1]] {
        LOGICAL X0*X1*X2 Z0*Z1*Z2
        STABILIZER Z0*Z1 Z1*Z2
    }
    GADGET G {
        INPUT Rep 0 1 2
        M 3
        READOUT rec[-1]
        OUTPUT Rep 0 1 2
        CONDITIONAL R5 LX0
    }
    """
    with pytest.raises(ValueError, match="R5 out of range"):
        build_jit_library(parse(source))


def test_conditional_invalid_logical_index() -> None:
    """Logical index out of range should raise ValueError."""
    source = """
    CODE Rep [[3,1,1]] {
        LOGICAL X0*X1*X2 Z0*Z1*Z2
        STABILIZER Z0*Z1 Z1*Z2
    }
    GADGET G {
        INPUT Rep 0 1 2
        M 3
        READOUT rec[-1]
        OUTPUT Rep 0 1 2
        CONDITIONAL R0 LX5
    }
    """
    with pytest.raises(ValueError, match="LX5 out of range"):
        build_jit_library(parse(source))


# ---------------------------------------------------------------------------
# PROPAGATE R-term routing (equivalent to CONDITIONAL R<j>)
# ---------------------------------------------------------------------------


def test_propagate_r_term_populates_logical_correction() -> None:
    """PROPAGATE with an R<k> term should XOR logical_correction[row, k].

    A source using ``PROPAGATE OUT.LX0 FROM ... R0`` must produce the
    same ``logical_correction`` matrix as one using
    ``CONDITIONAL R0 OUT.LX0``.
    """
    source = """
    CODE Rep [[3,1,1]] {
        LOGICAL X0*X1*X2 Z0*Z1*Z2
        STABILIZER Z0*Z1 Z1*Z2
    }
    GADGET G {
        INPUT Rep 0 1 2
        M 3
        READOUT rec[-1]
        OUTPUT Rep 0 1 2
        PROPAGATE LX0 FROM LX0 R0
    }
    """
    library = build_jit_library(parse(source))
    gadget = next(gt for gt in library.gadget_types if gt.base.name == "G")
    cc = gadget.base.logical_correction
    assert cc.rows == 4
    assert cc.cols == 1
    entries = set(zip(cc.i, cc.j))
    # LX0 maps to the Z-column (row 1) of the unified frame, matching
    # ``CONDITIONAL R0 LX0`` semantics.
    assert entries == {(1, 0)}


def test_propagate_r_term_matches_conditional_equivalent() -> None:
    """Two sources — one with CONDITIONAL R0 OUT.LX0, one with
    PROPAGATE OUT.LX0 FROM LX0 R0 — must produce identical
    ``logical_correction`` matrices.
    """
    conditional_source = """
    CODE Rep [[3,1,1]] {
        LOGICAL X0*X1*X2 Z0*Z1*Z2
        STABILIZER Z0*Z1 Z1*Z2
    }
    GADGET G {
        INPUT Rep 0 1 2
        M 3
        READOUT rec[-1]
        OUTPUT Rep 0 1 2
        CONDITIONAL R0 LX0
    }
    """
    propagate_source = """
    CODE Rep [[3,1,1]] {
        LOGICAL X0*X1*X2 Z0*Z1*Z2
        STABILIZER Z0*Z1 Z1*Z2
    }
    GADGET G {
        INPUT Rep 0 1 2
        M 3
        READOUT rec[-1]
        OUTPUT Rep 0 1 2
        PROPAGATE LX0 FROM LX0 R0
    }
    """
    lib_a = build_jit_library(parse(conditional_source))
    lib_b = build_jit_library(parse(propagate_source))
    cc_a = next(gt for gt in lib_a.gadget_types if gt.base.name == "G").base.logical_correction
    cc_b = next(gt for gt in lib_b.gadget_types if gt.base.name == "G").base.logical_correction
    assert set(zip(cc_a.i, cc_a.j)) == set(zip(cc_b.i, cc_b.j))


def test_propagate_r_term_xors_with_conditional() -> None:
    """A CONDITIONAL R0 and a PROPAGATE R0 targeting the same row cancel
    (XOR semantics), leaving logical_correction empty.
    """
    source = """
    CODE Rep [[3,1,1]] {
        LOGICAL X0*X1*X2 Z0*Z1*Z2
        STABILIZER Z0*Z1 Z1*Z2
    }
    GADGET G {
        INPUT Rep 0 1 2
        M 3
        READOUT rec[-1]
        OUTPUT Rep 0 1 2
        CONDITIONAL R0 LX0
        PROPAGATE LX0 FROM LX0 R0
    }
    """
    library = build_jit_library(parse(source))
    gadget = next(gt for gt in library.gadget_types if gt.base.name == "G")
    cc = gadget.base.logical_correction
    assert set(zip(cc.i, cc.j)) == set()


def test_propagate_r_term_invalid_readout_index() -> None:
    """PROPAGATE with an R-term whose index exceeds declared readouts
    must raise a clear error.
    """
    source = """
    CODE Rep [[3,1,1]] {
        LOGICAL X0*X1*X2 Z0*Z1*Z2
        STABILIZER Z0*Z1 Z1*Z2
    }
    GADGET G {
        INPUT Rep 0 1 2
        M 3
        READOUT rec[-1]
        OUTPUT Rep 0 1 2
        PROPAGATE LX0 FROM LX0 R5
    }
    """
    with pytest.raises(ValueError, match="R5 out of range"):
        build_jit_library(parse(source))


def test_propagate_r_term_does_not_leak_to_cp_pc() -> None:
    """An R-term inside PROPAGATE must not affect correction_propagation
    or physical_correction — those are cp/pc territory only.
    """
    with_r_source = """
    CODE Rep [[3,1,1]] {
        LOGICAL X0*X1*X2 Z0*Z1*Z2
        STABILIZER Z0*Z1 Z1*Z2
    }
    GADGET G {
        INPUT Rep 0 1 2
        M 3
        READOUT rec[-1]
        OUTPUT Rep 0 1 2
        PROPAGATE LX0 FROM LX0 R0
    }
    """
    without_r_source = """
    CODE Rep [[3,1,1]] {
        LOGICAL X0*X1*X2 Z0*Z1*Z2
        STABILIZER Z0*Z1 Z1*Z2
    }
    GADGET G {
        INPUT Rep 0 1 2
        M 3
        READOUT rec[-1]
        OUTPUT Rep 0 1 2
        PROPAGATE LX0 FROM LX0
    }
    """
    lib_with = build_jit_library(parse(with_r_source))
    lib_without = build_jit_library(parse(without_r_source))
    g_with = next(gt for gt in lib_with.gadget_types if gt.base.name == "G")
    g_without = next(gt for gt in lib_without.gadget_types if gt.base.name == "G")
    # cp and pc should be identical; only lc differs.
    cp_with = set(zip(g_with.base.correction_propagation.i, g_with.base.correction_propagation.j))
    cp_without = set(zip(g_without.base.correction_propagation.i, g_without.base.correction_propagation.j))
    pc_with = set(zip(g_with.base.physical_correction.i, g_with.base.physical_correction.j))
    pc_without = set(zip(g_without.base.physical_correction.i, g_without.base.physical_correction.j))
    assert cp_with == cp_without
    assert pc_with == pc_without
    # lc differs by exactly the R0 contribution.
    lc_with = set(zip(g_with.base.logical_correction.i, g_with.base.logical_correction.j))
    lc_without = set(zip(g_without.base.logical_correction.i, g_without.base.logical_correction.j))
    assert lc_with ^ lc_without == {(1, 0)}


# ---------------------------------------------------------------------------
# COMPOSE CONDITIONAL — synthesizes identity gadget and folds into
# composed logical_correction via merge().
# ---------------------------------------------------------------------------

_COND_COMPOSE_DEQ = """
CODE Rep [[3,1,1]] {
    LOGICAL X0*X1*X2 Z0*Z1*Z2
    STABILIZER Z0*Z1 Z1*Z2
}

GADGET PrepZ {
    R 0 1 2
    OUTPUT Rep 0 1 2
}

GADGET MeasZ {
    INPUT Rep 0 1 2
    M 0 1 2
    READOUT rec[-1]
}
"""


def test_compose_loss_passes_through_conditional_identity() -> None:
    source = """
    CODE C [[1,1,1]] { LOGICAL X0 Z0 }

    GADGET Pass {
        INPUT C 0
        LOSS_ERROR(0.1) 0
        M 1
        READOUT M0
        OUTPUT C 0
    }

    COMPOSE ConditionalPass {
        INPUT C 0
        Pass 0
        CONDITIONAL rec[-1] X0 0
        OUTPUT C 0
    }
    """

    library = build_jit_library(parse(source))
    composed = next(
        gadget
        for gadget in library.gadget_types
        if gadget.base.name == "ConditionalPass"
    )

    assert composed.base.HasField("loss_model")
    (loss,) = composed.base.loss_model.losses
    assert list(loss.child_output_qubits) == [0]


def test_compose_conditional_folds_into_logical_correction() -> None:
    """A COMPOSE block with ``CONDITIONAL rec[-1] X0 <wire>`` after a
    measurement gadget absorbs the conditional correction into the
    composed gadget's ``correction_propagation`` and
    ``physical_correction`` matrices (the merged ``logical_correction``
    is always empty by design — see canonical.py step 9).

    Applying logical X on logical qubit 0 flips the LZ_0 row
    (= z_column(0) = 1).  Through absorption, this becomes:
      * ``pc[1, m] ^= 1`` for each ``m`` in the readout's
        ``measurement_indices``;
      * ``cp[1, c] ^= 1`` for each input column ``c`` in
        ``rp[readout, *]``.
    """
    source = (
        _COND_COMPOSE_DEQ
        + """
COMPOSE C {
    INPUT Rep 5
    MeasZ IN(5)
    PrepZ OUT(5)
    CONDITIONAL rec[-1] X0 5
    OUTPUT Rep 5
}
"""
    )
    library = build_jit_library(parse(source))
    composed = next(gt for gt in library.gadget_types if gt.base.name == "C")
    assert len(composed.base.inputs) == 1
    assert len(composed.base.outputs) == 1
    assert len(composed.base.readouts) == 1

    # The merged logical_correction is always empty after absorption.
    lc = composed.base.logical_correction
    assert sorted(zip(lc.i, lc.j)) == []

    # Absorbed effect: row 1 (LZ_0) flipped by the readout's measurement(s)
    # and by the input cols feeding the readout via rp.
    readout = composed.base.readouts[0]
    rp = composed.base.readout_propagation
    pc = composed.base.physical_correction
    cp = composed.base.correction_propagation
    rp_input_cols_for_r0 = {c for r, c in zip(rp.i, rp.j) if r == 0}
    expected_pc_for_row1 = {(1, m) for m in readout.measurement_indices}
    expected_cp_for_row1 = {(1, c) for c in rp_input_cols_for_r0}
    actual_pc_for_row1 = {(r, c) for r, c in zip(pc.i, pc.j) if r == 1}
    actual_cp_for_row1 = {(r, c) for r, c in zip(cp.i, cp.j) if r == 1}
    assert actual_pc_for_row1 == expected_pc_for_row1
    assert actual_cp_for_row1 == expected_cp_for_row1
    # And no other rows acquired absorbed entries for this conditional.
    assert {r for r, _ in zip(pc.i, pc.j)} <= {1}
    assert {r for r, _ in zip(cp.i, cp.j)} <= {1}


def test_compose_conditional_y_flips_both_columns() -> None:
    """``CONDITIONAL rec[-1] Y0 <wire>`` absorbs into BOTH the row-0
    (LX_0) and row-1 (LZ_0) of the composed cp/pc matrices (Y = X·Z up
    to phase, so both symplectic partner columns flip)."""
    source = (
        _COND_COMPOSE_DEQ
        + """
COMPOSE C {
    INPUT Rep 5
    MeasZ IN(5)
    PrepZ OUT(5)
    CONDITIONAL rec[-1] Y0 5
    OUTPUT Rep 5
}
"""
    )
    library = build_jit_library(parse(source))
    composed = next(gt for gt in library.gadget_types if gt.base.name == "C")
    lc = composed.base.logical_correction
    assert sorted(zip(lc.i, lc.j)) == []  # lc is empty after absorption

    # Y0 absorbs into rows 0 (LX_0) and 1 (LZ_0).
    readout = composed.base.readouts[0]
    rp = composed.base.readout_propagation
    pc = composed.base.physical_correction
    rp_input_cols_for_r0 = {c for r, c in zip(rp.i, rp.j) if r == 0}
    pc_rows = {r for r, _ in zip(pc.i, pc.j)}
    assert pc_rows == {0, 1}, "Y0 absorbs into both row 0 (LX_0) and row 1 (LZ_0)"
    for target_row in (0, 1):
        expected = {(target_row, m) for m in readout.measurement_indices}
        actual = {(r, c) for r, c in zip(pc.i, pc.j) if r == target_row}
        assert actual == expected


def test_compose_conditional_multi_pauli() -> None:
    """``CONDITIONAL rec[-1] X0*Z0 <wire>`` absorbs into rows 0 (LX_0)
    and 1 (LZ_0) — same effect as Y0 for a single-logical-qubit code."""
    source = (
        _COND_COMPOSE_DEQ
        + """
COMPOSE C {
    INPUT Rep 5
    MeasZ IN(5)
    PrepZ OUT(5)
    CONDITIONAL rec[-1] X0*Z0 5
    OUTPUT Rep 5
}
"""
    )
    library = build_jit_library(parse(source))
    composed = next(gt for gt in library.gadget_types if gt.base.name == "C")
    lc = composed.base.logical_correction
    assert sorted(zip(lc.i, lc.j)) == []  # lc is empty after absorption

    pc = composed.base.physical_correction
    pc_rows = {r for r, _ in zip(pc.i, pc.j)}
    assert pc_rows == {0, 1}


def test_compose_conditional_cancellation() -> None:
    """``CONDITIONAL rec[-1] X0*X0 <wire>`` is a no-op (XOR cancellation):
    no absorbed entries appear in cp/pc/lc beyond what would be there
    without the conditional."""
    # Build the composition WITHOUT the cancelling conditional as a
    # reference for comparing absorbed matrices.
    reference = build_jit_library(
        parse(
            _COND_COMPOSE_DEQ
            + """
COMPOSE C {
    INPUT Rep 5
    MeasZ IN(5)
    PrepZ OUT(5)
    OUTPUT Rep 5
}
"""
        )
    )
    ref = next(gt for gt in reference.gadget_types if gt.base.name == "C")

    source = (
        _COND_COMPOSE_DEQ
        + """
COMPOSE C {
    INPUT Rep 5
    MeasZ IN(5)
    PrepZ OUT(5)
    CONDITIONAL rec[-1] X0*X0 5
    OUTPUT Rep 5
}
"""
    )
    library = build_jit_library(parse(source))
    composed = next(gt for gt in library.gadget_types if gt.base.name == "C")
    # Self-cancelling Pauli → identical matrices to the reference.
    assert composed.base.SerializeToString() == ref.base.SerializeToString(), (
        "self-cancelling CONDITIONAL X0*X0 should produce matrices "
        "identical to the no-conditional reference"
    )


def test_compose_conditional_multiple_corrections_xor() -> None:
    """Two CONDITIONALs on the same wire/readout combine via XOR.
    X0 absorbs into row 1; Z0 absorbs into row 0; together both rows
    acquire entries."""
    source = (
        _COND_COMPOSE_DEQ
        + """
COMPOSE C {
    INPUT Rep 5
    MeasZ IN(5)
    PrepZ OUT(5)
    CONDITIONAL rec[-1] X0 5
    CONDITIONAL rec[-1] Z0 5
    OUTPUT Rep 5
}
"""
    )
    library = build_jit_library(parse(source))
    composed = next(gt for gt in library.gadget_types if gt.base.name == "C")
    lc = composed.base.logical_correction
    assert sorted(zip(lc.i, lc.j)) == []  # lc is empty after absorption

    pc = composed.base.physical_correction
    pc_rows = {r for r, _ in zip(pc.i, pc.j)}
    # X0 → row 1; Z0 → row 0; combined → both rows have entries.
    assert pc_rows == {0, 1}


def test_compose_conditional_independent_readouts() -> None:
    """Two CONDITIONALs conditioned on different readouts each absorb
    into the cp/pc rows they target, indexed by their respective
    readouts' measurement_indices."""
    source = (
        _COND_COMPOSE_DEQ
        + """
COMPOSE C {
    INPUT Rep 5
    MeasZ IN(5)
    PrepZ OUT(5)
    MeasZ IN(5)
    PrepZ OUT(5)
    CONDITIONAL rec[-1] X0 5
    CONDITIONAL rec[-2] Z0 5
    OUTPUT Rep 5
}
"""
    )
    library = build_jit_library(parse(source))
    composed = next(gt for gt in library.gadget_types if gt.base.name == "C")
    lc = composed.base.logical_correction
    assert sorted(zip(lc.i, lc.j)) == []  # lc is empty after absorption
    assert len(composed.base.readouts) == 2

    pc = composed.base.physical_correction
    rp = composed.base.readout_propagation
    readout0 = composed.base.readouts[0]
    readout1 = composed.base.readouts[1]

    # Z0 conditioned on rec[-2] = readout 0 → row 0 (LX_0).
    # X0 conditioned on rec[-1] = readout 1 → row 1 (LZ_0).
    # The absorbed pc entries for each row come from each readout's own
    # measurement_indices, so the row→measurement mapping splits cleanly:
    pc_for_row0 = {(r, c) for r, c in zip(pc.i, pc.j) if r == 0}
    pc_for_row1 = {(r, c) for r, c in zip(pc.i, pc.j) if r == 1}
    assert pc_for_row0 == {(0, m) for m in readout0.measurement_indices}
    assert pc_for_row1 == {(1, m) for m in readout1.measurement_indices}


def test_compose_conditional_rec_out_of_range_raises() -> None:
    """rec[-k] referencing a future or non-existent readout raises."""
    source = (
        _COND_COMPOSE_DEQ
        + """
COMPOSE C {
    INPUT Rep 5
    CONDITIONAL rec[-1] X0 5
    MeasZ IN(5)
}
"""
    )
    with pytest.raises(ValueError, match="readout"):
        build_jit_library(parse(source))


def test_compose_conditional_unknown_wire_raises() -> None:
    """CONDITIONAL on a wire with no producer raises."""
    source = (
        _COND_COMPOSE_DEQ
        + """
COMPOSE C {
    INPUT Rep 5
    MeasZ IN(5)
    CONDITIONAL rec[-1] X0 99
}
"""
    )
    with pytest.raises(ValueError, match="wire"):
        build_jit_library(parse(source))
# ── build_jit_program ──────────────────────────────────────────────────────


def test_build_jit_program_populates_type_metadata_only() -> None:
    """``build_jit_program`` produces the type / measurement / readout
    metadata downstream PROGRAM compilation needs, and *omits* every
    decoder-side field (checks, errors, propagation matrices)."""
    source = """
    CODE Rep [[3,1,1]] {
        LOGICAL X0*X1*X2 Z0*Z1*Z2
        STABILIZER Z0*Z1 Z1*Z2
    }
    GADGET PrepareZ {
        R 0 1 2
        X_ERROR(0.01) 0 1 2
        OUTPUT Rep 0 1 2
    }
    GADGET MeasureZ {
        INPUT Rep 0 1 2
        M(0.01) 0 1 2
        READOUT rec[-3] rec[-2] rec[-1]
    }
    """
    qfile = parse(source)
    full = build_jit_library(qfile)
    program_lib = build_jit_program(qfile)

    full_by_name = {gt.base.name: gt for gt in full.gadget_types}
    program_by_name = {gt.base.name: gt for gt in program_lib.gadget_types}
    assert program_by_name.keys() == full_by_name.keys()

    for name, program_gt in program_by_name.items():
        full_gt = full_by_name[name]
        assert program_gt.base.gtype == full_gt.base.gtype
        assert len(program_gt.base.inputs) == len(full_gt.base.inputs)
        assert len(program_gt.base.outputs) == len(full_gt.base.outputs)
        assert len(program_gt.base.measurements) == len(full_gt.base.measurements)
        assert len(program_gt.base.readouts) == len(full_gt.base.readouts)
        assert [p.ptype for p in program_gt.base.inputs] == [
            p.ptype for p in full_gt.base.inputs
        ]
        assert [p.ptype for p in program_gt.base.outputs] == [
            p.ptype for p in full_gt.base.outputs
        ]

        assert len(program_gt.finished_checks) == 0
        assert len(program_gt.unfinished_checks) == 0
        assert len(program_gt.errors) == 0
        # ``correction_propagation`` is shape-only — rows/cols sized to
        # support VIRTUAL toggles, but no entries populated.
        assert len(program_gt.base.correction_propagation.i) == 0
        assert len(program_gt.base.correction_propagation.j) == 0


def test_build_jit_program_inlines_compose_as_synthetic_gadget() -> None:
    """COMPOSE definitions are inlined into synthetic gadgets so the
    lite library treats them uniformly with regular GADGETs — same
    gtype namespace, same shape metadata."""
    source = """
    CODE Rep [[3,1,1]] {
        LOGICAL X0*X1*X2 Z0*Z1*Z2
        STABILIZER Z0*Z1 Z1*Z2
    }
    GADGET PrepareZ {
        R 0 1 2
        OUTPUT Rep 0 1 2
    }
    COMPOSE PrepareTrio {
        PrepareZ 0
        PrepareZ 1
        PrepareZ 2
        OUTPUT Rep 0
        OUTPUT Rep 1
        OUTPUT Rep 2
    }
    """
    qfile = parse(source)
    program_lib = build_jit_program(qfile)

    by_name = {gt.base.name: gt for gt in program_lib.gadget_types}
    assert by_name.keys() == {"PrepareZ", "PrepareTrio"}
    trio = by_name["PrepareTrio"]
    assert len(trio.base.outputs) == 3
    assert len(trio.base.inputs) == 0
    # COMPOSE inherits the lite-builder invariants — no decoder data.
    assert len(trio.finished_checks) == 0
    assert len(trio.unfinished_checks) == 0
    assert len(trio.errors) == 0


def test_build_jit_program_drives_compile_program_for_jit() -> None:
    """The lite library has just enough metadata for
    :func:`compile_program_for_jit` to produce a valid program."""
    source = """
    CODE Rep [[3,1,1]] {
        LOGICAL X0*X1*X2 Z0*Z1*Z2
        STABILIZER Z0*Z1 Z1*Z2
    }
    GADGET PrepareZ {
        R 0 1 2
        OUTPUT Rep 0 1 2
    }
    GADGET MeasureZ {
        INPUT Rep 0 1 2
        M 0 1 2
        READOUT rec[-3] rec[-2] rec[-1]
    }
    PROGRAM Run {
        PrepareZ 0
        MeasureZ 0
    }
    """
    qfile = parse(source)
    program_lib = build_jit_program(qfile)
    program_def = next(
        d for d in qfile.definitions if isinstance(d, ProgramDefinition)
    )
    compiled, _assertions = compile_program_for_jit(program_lib, program_def)
    assert len(compiled) == 2
    gtype_of_name = {gt.base.name: gt.base.gtype for gt in program_lib.gadget_types}
    assert compiled[0][0].gadget.gtype == gtype_of_name["PrepareZ"]
    assert compiled[1][0].gadget.gtype == gtype_of_name["MeasureZ"]


@pytest.mark.parametrize("last_gate", ["I", "X", "H"])
@pytest.mark.parametrize("measurement", ["MX 0", "MX !0"])
@pytest.mark.parametrize("feedback", ["", "CZ rec[-1] 1"])
def test_logical_correction_rows_are_signed_stim_flows(last_gate, measurement, feedback):
    from deq.transpiler.jit_noise_builder import _compute_pc_logical_via_flows
    from deq.transpiler.jit_transpiler import PortColumnLayout

    # One-bit teleportation: the surviving qubit carries the input frame,
    # with a correction controlled by the random X measurement.
    body = f"RX 1\nCZ 0 1\n{measurement}\n{feedback}\n{last_gate} 1"
    code, gadget = parse(f"""
        CODE C [[1,1,1]] {{ LOGICAL X0 Z0 }}
        GADGET Transfer {{ INPUT C 0
            {body}
            OUTPUT C 1 }}
    """).definitions
    codes = {code.name: code}
    physical, propagation, flips = _compute_pc_logical_via_flows(
        gadget, codes, input_ports=gadget.input_ports, output_ports=gadget.output_ports,
        output_layout=PortColumnLayout(gadget.output_ports, codes),
    )

    # Ask Stim which signed relation holds for each output, independently
    # of how deq derives or represents the relation.
    circuit = stim.Circuit(body)
    for row, output in enumerate(("_X", "_Z")):
        expected = [
            (column, measured, flipped)
            for column, input_pauli in enumerate(("X_", "Z_"))
            for measured in (False, True)
            for flipped in (False, True)
            if circuit.has_flow(stim.Flow(
                input=stim.PauliString(input_pauli),
                output=stim.PauliString(("-" if flipped else "+") + output),
                measurements=[0] if measured else [],
            ))
        ]
        (column, measured, flipped), = expected
        assert {c for r, c in propagation if r == row} == {column}
        assert [m for r, m in physical if r == row] == ([0] if measured else [])
        assert (row in flips) == flipped
