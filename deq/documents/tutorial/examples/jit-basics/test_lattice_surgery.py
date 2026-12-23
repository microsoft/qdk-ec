"""Validate the physical 3aux instrument and its compiled surgery readouts."""

import hashlib
from dataclasses import replace
from pathlib import Path

import pytest
import stim

from deqagram import ComposeDefinition, ConditionalCorrection, DeqFile, GadgetDefinition, Instruction
from deq.circuit.parser import DefinitionIndex, parse
from deq.cli.jit import _annotate_stim_with_detectors
from deq.proto.deq_jit_pb2 import JitLibrary
from deq.transpiler.circuits.lowering import flatten_body
from deq.transpiler.actions.validation import validate_compiled_action
from deq.transpiler.compose_builder import bind_composed_readouts, compose_to_synthetic_gadget
from deq.transpiler.jit_library_builder import build_jit_library, build_jit_library_artifacts
from deq.transpiler.loss.model_none import NoLossModel
from deq.transpiler.program_timing import gadget_timing
from lattice_surgery import (
    _extraction_round_3aux,
    compile_case,
    extraction_round,
    load_circuit,
    patch_checks,
    surgery_library,
)


@pytest.mark.parametrize(
    "use_3aux,expected",
    [
        (False, "2eb07df5034678efb9cbcb579ed4437f81a6612d85ad3ca588457a3e25fa7c73"),
        (True, "117864972627719cd24c882962509d664ea08f70d3d92bfb121afd648e976d5a"),
    ],
)
def test_actions_preserve_the_physical_extraction(use_3aux, expected):
    source = surgery_library(3, 0.001, use_3aux=use_3aux)
    if not use_3aux:
        assert source == surgery_library(3, 0.001)
    document = parse(source)
    physical = "\n".join(
        f"{definition.name}:\n" + "\n".join(
            str(statement) for statement in flatten_body(definition.body)
            if isinstance(statement, Instruction)
        )
        for definition in document.definitions if isinstance(definition, GadgetDefinition)
    )
    assert hashlib.sha256(physical.encode()).hexdigest() == expected
    assert ("CX " in physical) is not use_3aux


@pytest.mark.parametrize("use_3aux", [False, True])
@pytest.mark.parametrize("circuit", ["brickwall", "ladder"])
def test_generated_actions_are_enforced_for_surgery_and_preparation(use_3aux, circuit):
    document = parse(surgery_library(3, 0.001, use_3aux=use_3aux, circuit=circuit))
    for definition in document.definitions:
        if isinstance(definition, (GadgetDefinition, ComposeDefinition)):
            assert definition.action is not None, definition.name
            assert not any(
                isinstance(statement, ConditionalCorrection)
                for statement in definition.body
            )
    build_jit_library(document, loss_model=NoLossModel())
    merge_name = "RX1_MZZ" if circuit == "ladder" else "MZZ"
    merge = next(item for item in document.definitions if item.name == merge_name)
    wrong_action = [
        replace(statement, name="MXX") if isinstance(statement, Instruction) else statement
        for statement in merge.action
    ]
    invalid = replace(
        document,
        definitions=[
            replace(item, action=wrong_action) if item is merge else item
            for item in document.definitions
        ],
    )
    with pytest.raises(ValueError, match="ACTION"):
        build_jit_library(invalid, loss_model=NoLossModel())


@pytest.mark.parametrize("use_3aux", [False, True])
@pytest.mark.parametrize("circuit", ["brickwall", "ladder"])
def test_program_feedforward_realizes_cnot_with_compiled_frames_fixed(use_3aux, circuit):
    definitions = DefinitionIndex.from_file(
        parse(surgery_library(3, 0, use_3aux=use_3aux, circuit=circuit))
    )
    protocol = ComposeDefinition(
        "CnotAudit",
        body=[replace(statement, decorators=[]) for statement in definitions.programs["CNOT"].body],
    )
    document = DeqFile(definitions=[
        *definitions.codes.values(),
        *definitions.gadgets.values(),
        *definitions.composes.values(),
        protocol,
    ])
    artifacts = build_jit_library_artifacts(document, loss_model=NoLossModel())
    compiled = artifacts.gadget_artifacts_by_name[protocol.name].jit_type.base
    expected = parse("""
GADGET Ideal {} ACTION {
    INPUT SurfaceCode 0
    INPUT SurfaceCode 1
    CX 0 1
    REPEAT 3 { RX 2 M 2 }
    OUTPUT SurfaceCode 0
    OUTPUT SurfaceCode 1
}
""").definitions[0].action
    physical = compose_to_synthetic_gadget(
        protocol, definitions.gadgets, definitions.composes, definitions.codes
    )
    bind_composed_readouts(
        physical, definitions.codes,
        readouts=compiled.readouts, readout_propagation=compiled.readout_propagation,
    )
    validate_compiled_action(replace(physical, action=expected), definitions.codes, compiled)


@pytest.mark.parametrize("use_3aux", [False, True])
def test_measurement_noise_keeps_only_measurement_flips(use_3aux: bool):
    circuit_noise = surgery_library(3, 0.001, use_3aux=use_3aux)
    source = surgery_library(3, 0.001, use_3aux=use_3aux, noise="measurement")
    assert "DEPOLARIZE" not in source and "_ERROR" not in source
    assert source.count("(0.001)") == sum(
        line.split()[0].startswith("M") for line in circuit_noise.splitlines() if "(0.001)" in line
    )
    with pytest.raises(ValueError, match="noise must be one of"):
        surgery_library(3, 0.001, noise="idle")


@pytest.mark.parametrize("check_index", range(8))
def test_3aux_measures_only_the_requested_bulk_or_boundary_parity(check_index: int):
    data = {(row, column): 3 * row + column for row in range(3) for column in range(3)}
    check = patch_checks(data, 3, 3)[check_index]
    lines, syndromes = _extraction_round_3aux(data, [check], 0)
    circuit = stim.Circuit("\n".join(lines))
    stabilizer = stim.PauliString(9)
    for qubit in check.qubits:
        stabilizer[qubit] = check.basis
    assert circuit.has_all_flows(
        [
            stim.Flow(input=stabilizer, output=stabilizer),
            stim.Flow(input=stabilizer, measurements=syndromes[0]),
            stim.Flow(output=stabilizer, measurements=syndromes[0]),
        ],
        unsigned=False,
    )
    assert circuit.num_measurements == (12 if len(check.qubits) == 4 else 4)
    assert len(syndromes[0]) == (6 if len(check.qubits) == 4 else 2)

    conjugate = "X" if check.basis == "Z" else "Z"
    for qubit in check.qubits:
        commuting = stim.PauliString(9)
        commuting[qubit] = check.basis
        assert circuit.has_flow(stim.Flow(input=commuting, output=commuting))
        anticommuting = stim.PauliString(9)
        anticommuting[qubit] = conjugate
        assert circuit.solve_flow_measurements(
            [stim.Flow(input=anticommuting, output=anticommuting)]
        ) == [None]
        for other in check.qubits:
            if other != qubit:
                commuting_pair = anticommuting.copy()
                commuting_pair[other] = conjugate
                assert circuit.solve_flow_measurements(
                    [stim.Flow(input=commuting_pair, output=commuting_pair)]
                )[0] is not None


@pytest.mark.parametrize("rows,columns", [(3, 3), (5, 5), (7, 7), (3, 7), (7, 3)])
@pytest.mark.parametrize("first_basis", ["X", "Z"])
def test_3aux_round_schedule_noise_and_stabilizer_flows(
    rows: int, columns: int, first_basis: str
):
    probability = 0.002
    data = {
        (row, column): row * columns + column
        for row in range(rows)
        for column in range(columns)
    }
    checks = patch_checks(data, rows, columns)
    lines, syndromes = _extraction_round_3aux(
        data, checks, probability, first_basis=first_basis
    )
    circuit = stim.Circuit("\n".join(lines))
    bulk = (rows - 1) * (columns - 1)
    boundary = rows + columns - 2
    assert circuit.num_qubits == rows * columns + 3 * bulk + boundary
    assert circuit.num_measurements == 12 * bulk + 4 * boundary
    assert circuit.num_ticks == 8
    if first_basis == "Z":
        assert lines == extraction_round(data, checks, probability, use_3aux=True)

    used: set[int] = set()
    noised: list[int] = []
    for index, instruction in enumerate(circuit):
        assert instruction.name in {
            "R", "X_ERROR", "M", "MX", "MXX", "MZZ",
            "DEPOLARIZE1", "DEPOLARIZE2", "TICK",
        }
        if instruction.name == "TICK":
            assert sorted(noised) == list(range(circuit.num_qubits))
            used.clear()
            noised.clear()
        elif instruction.name in {"DEPOLARIZE1", "DEPOLARIZE2"}:
            noised.extend(target.value for target in instruction.targets_copy())
        elif instruction.name in {"M", "MX", "MXX", "MZZ"}:
            support = {target.value for target in instruction.targets_copy()}
            assert not used & support
            used.update(support)
            assert instruction.gate_args_copy() == [probability]
            noise = circuit[index + 1]
            assert noise.name == f"DEPOLARIZE{len(support)}"
            assert noise.gate_args_copy() == [probability]
            assert noise.targets_copy()[:len(support)] == instruction.targets_copy()
            if len(support) == 1:
                assert support.isdisjoint(data.values())

    noiseless = circuit.without_noise()
    for check, measurements in zip(checks, syndromes):
        stabilizer = stim.PauliString(rows * columns)
        for qubit in check.qubits:
            stabilizer[qubit] = check.basis
        flow = (
            stim.Flow(input=stabilizer, measurements=measurements)
            if check.basis == first_basis
            else stim.Flow(output=stabilizer, measurements=measurements)
        )
        assert noiseless.has_flow(flow)
        assert all(
            measurements is not None
            for measurements in noiseless.solve_flow_measurements(
                [stim.Flow(input=stabilizer), stim.Flow(output=stabilizer)]
            )
        )


@pytest.mark.parametrize("distance,seed", [(3, 42), (3, 4), (3, 7), (3, 5), (5, 5)])
@pytest.mark.parametrize("basis", ["X", "Z"])
def test_3aux_compiled_cnot_has_deterministic_readouts_and_requested_distance(
    tmp_path: Path, distance: int, seed: int, basis: str
):
    configuration = compile_case(
        tmp_path, distance=distance, probability=0.001, width=2, layers=1,
        basis=basis, seed=seed, use_3aux=True,
    )
    assert configuration["use_3aux"] is True
    _, _, _, verification = load_circuit(tmp_path)
    assert verification["source_and_expanded_wiring_agree"]
    library = JitLibrary.FromString((tmp_path / "circuit.deq.jit").read_bytes())
    _annotate_stim_with_detectors(
        library, str(tmp_path / "circuit.stim"), configuration["assertions"]
    )
    circuit = stim.Circuit.from_file(tmp_path / "circuit.stim")
    assert circuit.num_measurements == configuration["measurements"]
    assert circuit.num_detectors > 0
    assert circuit.num_observables == 2
    circuit.detector_error_model()
    assert len(circuit.shortest_graphlike_error()) == distance
    assert not circuit.without_noise().compile_detector_sampler(seed=42).sample(
        128, append_observables=True
    ).any()
    assert circuit.compile_detector_sampler(seed=42).sample(128).any()


def test_3aux_metadata_only_brickwall_preserves_wiring_and_timing(tmp_path: Path):
    configuration = compile_case(
        tmp_path, distance=7, probability=0.001, width=4, layers=2,
        basis="X", seed=42, export_physical=False, use_3aux=True,
    )
    loaded, _, _, verification = load_circuit(tmp_path)
    assert loaded["use_3aux"] is True
    assert not (tmp_path / "circuit.stim").exists()
    assert configuration["input_kind"] == "metadata_only"
    assert verification["cnots"] == 3
    assert verification["remote_pauli_dependencies"] == 9
    library = JitLibrary.FromString((tmp_path / "circuit.deq.jit").read_bytes())
    by_name = {item.base.name: item.base for item in library.gadget_types}
    measurements_per_round = 12 * 6**2 + 4 * 12
    assert len(by_name["PrepareXNonFT"].measurements) == measurements_per_round
    assert len(by_name["Syndrome"].measurements) == 7 * measurements_per_round
    timings = [gadget_timing(item.gadget) for item in library.program]
    assert all(timing is not None for timing in timings)
    assert max(timing.end for timing in timings if timing is not None) == 7 * 70_000_000 + 10_000_000


@pytest.mark.parametrize("distance,probability", [(2, 0.001), (3, -0.001), (3, 0.5)])
def test_3aux_retains_library_validation(distance: int, probability: float):
    with pytest.raises(ValueError):
        surgery_library(distance, probability, use_3aux=True)
