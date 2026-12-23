"""Native, signed subsystem-code analysis, independent of ACTION contracts."""

import builtins
from pathlib import Path
import random

import pytest
from binar import BitMatrix, rank
from paulimer import SparsePauli
from deqagram import CodeDefinition, ComposeDefinition, GadgetDefinition

from deq.circuit.parser import parse, render_and_parse_file
from deq.transpiler.actions.analysis import (
    LogicalAction,
    LogicalPauliFlow,
    compose_action,
    gadget_action,
)

QUBIT = "CODE Q [[1,1]] { LOGICAL X0 Z0 }\n"
BERYLLIUM = Path(__file__).parents[2] / "documents/examples/beryllium_code"


def _analyze(source, name="G"):
    definitions = parse(source).definitions
    codes = {
        item.name: item for item in definitions if isinstance(item, CodeDefinition)
    }
    gadgets = {
        item.name: item for item in definitions if isinstance(item, GadgetDefinition)
    }
    composes = {
        item.name: item for item in definitions if isinstance(item, ComposeDefinition)
    }
    if name in gadgets:
        return gadget_action(gadgets[name], codes)
    return compose_action(composes[name], codes, gadgets, composes)


def _mapping(pairs):
    return {SparsePauli(source): SparsePauli(target) for source, target in pairs}


@pytest.mark.parametrize("output", ["X0", "-Z1", "i", "-i"])
def test_observables_validate_identity_side(output):
    action = LogicalAction(
        mapping_flows=(),
        observable_flows=(
            LogicalPauliFlow(SparsePauli.z(0), SparsePauli.identity(), (0,)),
            LogicalPauliFlow(SparsePauli.x(1), SparsePauli(output), (1,)),
        ),
        stabilizer_flows=(),
        measurement_checks=(),
        location_count=0,
    )
    with pytest.raises(
        ValueError, match=r"observable flows require output_pauli to be \+I or -I"
    ):
        _ = action.observables


@pytest.mark.parametrize("input_pauli", ["X0", "-Z1", "-I", "i", "-i"])
def test_stabilizers_validate_identity_side(input_pauli):
    action = LogicalAction(
        mapping_flows=(),
        observable_flows=(),
        stabilizer_flows=(
            LogicalPauliFlow(SparsePauli.identity(), SparsePauli.z(0)),
            LogicalPauliFlow(SparsePauli(input_pauli), SparsePauli.z(1)),
        ),
        measurement_checks=(),
        location_count=0,
    )
    with pytest.raises(
        ValueError, match=r"stabilizer flows require input_pauli to be \+I"
    ):
        _ = action.stabilizers


@pytest.mark.parametrize("output", ["I", "-I"])
def test_valid_identity_sides_preserve_signs(output):
    action = LogicalAction(
        mapping_flows=(),
        observable_flows=(
            LogicalPauliFlow(SparsePauli.z(0), SparsePauli(output), (0,)),
        ),
        stabilizer_flows=(
            LogicalPauliFlow(SparsePauli.identity(), -SparsePauli.z(1), (1,)),
        ),
        measurement_checks=(),
        location_count=0,
    )
    expected = SparsePauli.z(0) if output == "I" else -SparsePauli.z(0)
    assert action.observables.generators == [expected]
    assert action.stabilizers.generators == [-SparsePauli.z(1)]


def test_empty_flow_groups_have_valid_identity_sides():
    action = LogicalAction((), (), (), (), 0)
    assert action.observables.generators == []
    assert action.stabilizers.generators == []


@pytest.mark.parametrize(
    "gate,expected",
    [
        ("", [("X0", "X0"), ("Z0", "Z0")]),
        ("H 0", [("X0", "Z0"), ("Z0", "X0")]),
        ("S 0", [("X0", "Y0"), ("Z0", "Z0")]),
        ("S_DAG 0", [("X0", "-Y0"), ("Z0", "Z0")]),
        ("Y 0", [("X0", "-X0"), ("Z0", "-Z0")]),
    ],
)
def test_signed_unitary_mapping(gate, expected):
    action = _analyze(QUBIT + f"GADGET G {{ INPUT Q 0 {gate} OUTPUT Q 0 }}")
    assert action.mapping == _mapping(expected)
    assert not action.observable_flows
    assert not action.stabilizer_flows
    assert all(not flow.measurements for flow in action.mapping_flows)


@pytest.mark.parametrize(
    "filename,kind",
    [
        ("0000_syndrome", "identity"),
        ("0005_cx_all", "cx"),
        ("0045_fold_h_9", "h"),
        ("0035_fold_s_9", "s"),
        ("0075_permute_0", "permute"),
        ("0001_prepare_x_all", "prepare-x"),
        ("0002_prepare_z_all", "prepare-z"),
        ("0003_measure_x_all", "measure-x"),
        ("0004_measure_z_all", "measure-z"),
    ],
)
def test_retained_beryllium_acceptance(filename, kind):
    document = render_and_parse_file(BERYLLIUM / f"{filename}.deq", mako_defs={})
    codes = {
        item.name: item
        for item in document.definitions
        if isinstance(item, CodeDefinition)
    }
    gadget = next(
        item for item in document.definitions if isinstance(item, GadgetDefinition)
    )
    result = gadget_action(gadget, codes)
    expected = {}
    if kind.startswith("measure"):
        assert not result.mapping
        axis = "X" if kind == "measure-x" else "Z"
        assert {SparsePauli(f"{axis}{index}") for index in range(6)} == set(
            result.observables.generators
        )
        assert all(flow.measurements for flow in result.observable_flows)
        return
    if kind.startswith("prepare"):
        assert not result.mapping
        axis = "X" if kind == "prepare-x" else "Z"
        assert {SparsePauli(f"{axis}{index}") for index in range(6)} == set(
            result.stabilizers.generators
        )
        return
    for index in range(12 if kind == "cx" else 6):
        x_image, z_image = f"X{index}", f"Z{index}"
        if kind == "cx":
            if index < 6:
                x_image += f" X{index + 6}"
            else:
                z_image = f"Z{index - 6} " + z_image
        elif kind == "h":
            target = {1: 4, 4: 1}.get(index, index)
            x_image, z_image = f"Z{target}", f"X{target}"
        elif kind == "s":
            x_image = ["-Y0", "-X1 Z4", "Y2", "-Y3", "Z1 X4", "Y5"][index]
        elif kind == "permute":
            target = {0: 5, 1: 4, 4: 1, 5: 0}.get(index, index)
            x_image, z_image = f"X{target}", f"Z{target}"
        expected[SparsePauli.x(index)] = SparsePauli(x_image)
        expected[SparsePauli.z(index)] = SparsePauli(z_image)
    assert result.mapping == expected
    assert not result.observable_flows
    assert not result.stabilizer_flows


@pytest.mark.parametrize(
    "body,expected",
    [("R 0", "Z0"), ("R 0 X 0", "-Z0"), ("RY 0", "Y0"), ("RY 0 Z 0", "-Y0")],
)
def test_preparation_without_input_allocation(body, expected):
    action = _analyze(QUBIT + f"GADGET G {{ {body} OUTPUT Q 0 }}")
    assert not action.mapping
    assert action.stabilizers.generators == [SparsePauli(expected)]
    assert not action.stabilizer_flows[0].measurements


@pytest.mark.parametrize(
    "basis,inverted", [("Z", False), ("Z", True), ("Y", False), ("Y", True)]
)
def test_signed_observables_without_outputs_or_readout(basis, inverted):
    action = _analyze(
        QUBIT + f"GADGET G {{ INPUT Q 53 M{basis} {'!' if inverted else ''}53 }}"
    )
    expected = SparsePauli(f"{'-' if inverted else ''}{basis}0")
    assert action.observables.generators == [expected]
    assert action.observable_flows[0].measurements == (0,)
    assert not action.mapping


def test_measurement_dependent_mapping_is_not_an_unsigned_tableau():
    action = _analyze(QUBIT + """
        GADGET G { INPUT Q 7 R 999 CX 7 999 MX !7 OUTPUT Q 999 }
    """)
    assert action.mapping == _mapping([("X0", "-X0"), ("Z0", "Z0")])
    assert action.mapping_flows[0].measurements == (0,)
    assert action.mapping_flows[1].measurements == ()


def test_input_stabilizers_reduce_record_signs_and_redundant_generators():
    action = _analyze("""
        CODE Enc [[2,1]] { LOGICAL X0 Z0 STABILIZER Z1 Z1 }
        GADGET G { INPUT Enc 1 8 M !8 OUTPUT Enc 1 8 }
    """)
    assert action.mapping == _mapping([("X0", "X0"), ("Z0", "Z0")])
    assert not action.observable_flows
    assert len(action.measurement_checks) == 1
    assert action.measurement_checks[0].output_pauli == -SparsePauli.identity()
    assert action.measurement_checks[0].measurements == (0,)


@pytest.mark.parametrize(
    "definitions,value",
    [
        ("GADGET G { INPUT Q 5 MPAD 1 OUTPUT Q 5 }", 1),
        (
            "GADGET Pad { INPUT Q 5 MPAD 0 OUTPUT Q 5 } "
            "COMPOSE G { INPUT Q 3 Pad 3 OUTPUT Q 3 }",
            0,
        ),
    ],
)
def test_padding_values_are_not_relabelled_as_qubits(definitions, value):
    action = _analyze(QUBIT + definitions)
    assert action.mapping == _mapping([("X0", "X0"), ("Z0", "Z0")])
    expected = -SparsePauli.identity() if value else SparsePauli.identity()
    assert [
        (check.output_pauli, check.measurements) for check in action.measurement_checks
    ] == [(expected, (0,))]


def test_gauge_is_not_assumed_initialized_and_sparse_labels_are_bounded():
    action = _analyze("""
        CODE Gauge [[3,1]] { LOGICAL X0 Z0 }
        GADGET G {
            INPUT Gauge 1000000000 2000000000 3000000000
            CX 2000000000 1000000000
            OUTPUT Gauge 1000000000 2000000000 3000000000
        }
    """)
    assert action.mapping == _mapping([("X0", "X0")])
    assert not action.stabilizer_flows


def test_input_only_and_output_only_registers_need_not_overlap():
    action = _analyze(QUBIT + "GADGET G { INPUT Q 5 OUTPUT Q 90 }")
    assert not action.mapping
    assert not action.stabilizer_flows
    assert not action.observable_flows


def test_multiple_codes_and_declared_basis_order():
    action = _analyze(QUBIT + """
        CODE Rep [[2,1]] { LOGICAL X0*X1 Z0 STABILIZER Z0*Z1 }
        GADGET G {
            INPUT Rep 10 20 INPUT Q 5
            CX 10 5
            OUTPUT Rep 10 20 OUTPUT Q 5
        }
    """)
    assert action.mapping == _mapping(
        [
            ("X0", "X0 X1"),
            ("Z0", "Z0"),
            ("X1", "X1"),
            ("Z1", "Z0 Z1"),
        ]
    )


def test_logical_y_representatives_preserve_phases():
    action = _analyze("""
        CODE Rotated [[1,1]] { LOGICAL Y0 Z0 }
        GADGET G { INPUT Rotated 10 H 10 OUTPUT Rotated 10 }
    """)
    assert action.mapping == _mapping([("X0", "-X0"), ("Z0", "-Y0")])


@pytest.mark.parametrize("target", ["LZ1", "OUT1.LZ0"])
def test_virtual_targets_use_combined_or_port_local_basis(target):
    action = _analyze(QUBIT + f"""
        GADGET G {{
            INPUT Q 7 INPUT Q 19 OUTPUT Q 7 OUTPUT Q 19 VIRTUAL {target}
        }}
    """)
    assert action.mapping == _mapping(
        [("X0", "X0"), ("Z0", "Z0"), ("X1", "-X1"), ("Z1", "Z1")]
    )


@pytest.mark.parametrize("target", ["IN0.LZ0", "OUT2.LZ0", "OUT0.LX1", "LX2"])
def test_invalid_virtual_targets_raise(target):
    with pytest.raises(ValueError):
        _analyze(QUBIT + f"GADGET G {{ INPUT Q 0 OUTPUT Q 0 VIRTUAL {target} }}")


def test_physical_feedback_is_explicitly_omitted():
    with pytest.warns(UserWarning, match="measurement-record-controlled CX"):
        action = _analyze(QUBIT + """
            GADGET G { INPUT Q 0 RX 1 M 1 CX rec[-1] 0 OUTPUT Q 0 }
        """)
    assert action.mapping == _mapping([("X0", "X0"), ("Z0", "Z0")])
    assert all(not flow.measurements for flow in action.mapping_flows)


def test_conditional_and_nested_virtual_omissions_are_warned():
    with pytest.warns(UserWarning) as captured:
        action = _analyze(QUBIT + """
            GADGET G {
                INPUT Q 0 RX 1 M 1
                REPEAT 2 { VIRTUAL LZ0 } OUTPUT Q 0 CONDITIONAL M0 LX0
            }
        """)
    assert any("CONDITIONAL" in str(w.message) for w in captured)
    assert any("nested VIRTUAL" in str(w.message) for w in captured)
    assert action.mapping == _mapping([("X0", "X0"), ("Z0", "Z0")])


def test_decode_view_noise_annotations_and_contracts_do_not_change_analysis():
    action = _analyze(QUBIT + """
        GADGET G {
            INPUT Q 9 @SIMULATE_ONLY X 9 @DECODE_ONLY H 9
            X_ERROR(0.1) 1000000000 MPAD 1
            OUTPUT Q 9 PROPAGATE LX0 FROM
        } ACTION { INPUT Q 0 OUTPUT Q 0 }
    """)
    assert action.mapping == _mapping([("X0", "Z0"), ("Z0", "X0")])
    assert action.location_count == 1


@pytest.mark.parametrize("decorator", ["", "@CLIFFORD_PROXY"])
def test_non_clifford_analysis_is_conservative_not_exact(decorator):
    with pytest.warns(UserWarning, match="conservative dephasing"):
        action = _analyze(QUBIT + f"GADGET G {{ INPUT Q 0 {decorator} T 0 OUTPUT Q 0 }}")
    assert action.mapping == _mapping([("Z0", "Z0")])


def test_no_errata_or_stim_import_is_required(monkeypatch):
    original = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name.split(".")[0] in ("errata", "stim"):
            raise AssertionError(f"unexpected optional dependency: {name}")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    from deq.transpiler.actions.analysis import gadget_action as native_entry

    assert native_entry is gadget_action
    assert _analyze(QUBIT + "GADGET G { INPUT Q 0 OUTPUT Q 0 }").mapping


@pytest.mark.parametrize(
    "source,message",
    [
        ("GADGET G { INPUT Missing 0 }", "undefined CODE"),
        ("GADGET G { R 0 }", "neither INPUT nor OUTPUT"),
    ],
)
def test_allocation_and_conversion_errors(source, message):
    with pytest.raises(ValueError, match=message):
        _analyze(source)


def test_nested_repeats_and_distinct_output_registers():
    action = _analyze(QUBIT + """
        GADGET Teleport {
            INPUT Q 10 R 20 CX 10 20 MX 10 OUTPUT Q 20
        }
        COMPOSE Inner { INPUT Q 6 Teleport 6 OUTPUT Q 6 }
        COMPOSE G { INPUT Q 100 REPEAT 2 { Inner 100 } OUTPUT Q 100 }
    """)
    assert action.mapping == _mapping([("X0", "X0"), ("Z0", "Z0")])
    assert action.mapping_flows[0].measurements == (0, 1)
    assert action.applications == ("Teleport", "Teleport")


def test_output_permutation_tracks_live_positions_across_gadgets():
    action = _analyze("""
        CODE Pair [[2,2]] { LOGICAL X0 Z0 LOGICAL X1 Z1 }
        GADGET Permute { INPUT Pair 10 20 OUTPUT Pair 20 10 }
        GADGET HFirst { INPUT Pair 10 20 H 10 OUTPUT Pair 10 20 }
        COMPOSE G { INPUT Pair 4 Permute 4 HFirst 4 OUTPUT Pair 4 }
    """)
    assert action.mapping == _mapping(
        [
            ("X0", "X1"),
            ("Z0", "Z1"),
            ("X1", "Z0"),
            ("Z1", "X0"),
        ]
    )


def test_composition_does_not_reuse_unknown_ancilla_state():
    action = _analyze(QUBIT + """
        GADGET Scratch { R 8 }
        GADGET Use { INPUT Q 0 CX 8 0 OUTPUT Q 0 }
        COMPOSE G { INPUT Q 5 Scratch Use 5 OUTPUT Q 5 }
    """)
    assert action.mapping == _mapping([("X0", "X0")])


def test_split_merge_changes_codes_on_live_wires():
    action = _analyze(QUBIT + """
        CODE Pair [[2,2]] { LOGICAL X0 Z0 LOGICAL X1 Z1 }
        GADGET Split { INPUT Pair 10 20 OUTPUT Q 10 OUTPUT Q 20 }
        GADGET Merge { INPUT Q 10 INPUT Q 20 OUTPUT Pair 10 20 }
        COMPOSE G {
            INPUT Pair 0 Split IN(0) OUT(0 1)
            Merge IN(0 1) OUT(0) OUTPUT Pair 0
        }
    """)
    assert action.mapping == _mapping(
        [("X0", "X0"), ("Z0", "Z0"), ("X1", "X1"), ("Z1", "Z1")]
    )


def test_all_gauge_code_has_no_logical_action():
    action = _analyze(
        "CODE Gauge [[1,0]] {} GADGET G { INPUT Gauge 3 R 3 OUTPUT Gauge 3 }"
    )
    assert not action.mapping
    assert not action.observable_flows
    assert not action.stabilizer_flows


def test_fully_constrained_input_code_supplies_preparation_without_extra_qubits():
    action = _analyze(QUBIT + """
        CODE Zero [[1,0]] { STABILIZER Z0 }
        GADGET G { INPUT Zero 500 H 500 OUTPUT Q 500 }
    """)
    assert not action.mapping
    assert action.stabilizers.generators == [SparsePauli.x(0)]
    assert action.location_count == 1


def test_mpp_bridge_preserves_product_locations_and_logical_observables():
    action = _analyze("""
        CODE Q3 [[3,3]] { LOGICAL X0 Z0 LOGICAL X1 Z1 LOGICAL X2 Z2 }
        GADGET G { INPUT Q3 9 2 17 MPP X9*Y2 Z17 }
    """)
    assert not action.mapping
    assert action.observables.binary_rank == 2
    assert SparsePauli("X0 Y1") in action.observables
    assert SparsePauli("Z2") in action.observables
    assert {flow.measurements for flow in action.observable_flows} == {(0,), (1,)}


def test_composition_omits_child_virtual_and_compose_correction():
    source = QUBIT + """
        GADGET Child { INPUT Q 0 OUTPUT Q 0 VIRTUAL LZ0 }
        COMPOSE G { INPUT Q 0 Child 0 CX rec[-1] 0 OUTPUT Q 0 }
    """
    assert _analyze(source, "Child").mapping[SparsePauli.x(0)] == -SparsePauli.x(0)
    with pytest.warns(UserWarning) as captured:
        action = _analyze(source)
    assert any("child Child VIRTUAL/CONDITIONAL" in str(w.message) for w in captured)
    assert any("compose CX" in str(w.message) for w in captured)
    assert action.mapping[SparsePauli.x(0)] == SparsePauli.x(0)


def test_non_clifford_compose_correction_is_omitted_not_missing():
    with pytest.warns(UserWarning, match="compose T correction is omitted"):
        action = _analyze(QUBIT + """
            GADGET Child { INPUT Q 0 OUTPUT Q 0 }
            COMPOSE G { INPUT Q 0 Child 0 T 0 OUTPUT Q 0 }
        """)
    assert action.mapping == _mapping([("X0", "X0"), ("Z0", "Z0")])


def test_location_count_counts_cx_pairs_and_skips_padding():
    action = _analyze(QUBIT + "GADGET G { INPUT Q 0 R 1 CX 0 1 1 0 M 1 MPAD 1 OUTPUT Q 0 }")
    assert action.location_count == 4


@pytest.mark.parametrize(
    "body,message",
    [
        ("COMPOSE G { INPUT Q 0 G 0 OUTPUT Q 0 }", "circular COMPOSE"),
        ("COMPOSE G { INPUT Q 0 Missing IN(0) OUT(0) OUTPUT Q 0 }", "missing gadget"),
        ("COMPOSE G { INPUT Q 0 Missing 0 OUTPUT Q 0 }", "missing gadget"),
        (
            "GADGET Child { INPUT Missing 0 } COMPOSE G { INPUT Q 0 Child 0 }",
            "undefined CODE",
        ),
    ],
)
def test_composition_dependency_errors(body, message):
    with pytest.raises(ValueError, match=message):
        _analyze(QUBIT + body)


@pytest.mark.parametrize(
    "body,message",
    [
        ("INPUT Q 0 I 0 1 OUTPUT Q 0", "target"),
        ("INPUT Q 0 I IN(0 1) OUT(0) OUTPUT Q 0", "wire"),
        ("INPUT Q 0 I 0 OUTPUT Q 0 OUTPUT Q 0", "multiple OUTPUT"),
        ("INPUT Q 0 I 0", "still live"),
        ("INPUT Other 0 I 0 OUTPUT Q 0", "port type mismatch"),
    ],
)
def test_inspection_and_compilation_share_compose_interface_checks(body, message):
    from deq.transpiler.jit_library_builder import build_jit_library
    from deq.transpiler.loss.model_none import NoLossModel

    source = QUBIT + """
        CODE Other [[1,1]] { LOGICAL X0 Z0 }
        GADGET I { INPUT Q 0 OUTPUT Q 0 }
    """ + f"COMPOSE G {{ {body} }}"
    with pytest.raises(ValueError, match=message) as analysis_error:
        _analyze(source)
    with pytest.raises(ValueError, match=message) as compilation_error:
        build_jit_library(parse(source), loss_model=NoLossModel())
    assert str(analysis_error.value) == str(compilation_error.value)


def test_signed_instrument_relations_against_independent_stim_oracle():
    stim = pytest.importorskip("stim")
    from deq.transpiler.circuits.metadata import sparse_pauli_to_symplectic

    def stim_pauli(pauli):
        result = stim.PauliString(3)
        for qubit in pauli.support:
            result[qubit] = pauli[qubit]
        result.sign = pauli.phase
        return result

    def sparse_pauli(pauli):
        result = SparsePauli.identity()
        for index in range(len(pauli)):
            if pauli[index]:
                result *= SparsePauli(f"{'_XYZ'[pauli[index]]}{index}")
        return result

    def bits(input_pauli, output_pauli, measurements, count):
        return (
            sparse_pauli_to_symplectic(input_pauli, 3)
            + sparse_pauli_to_symplectic(output_pauli, 3)
            + [index in measurements for index in range(count)]
        )

    generator = random.Random(1557)
    for _ in range(40):
        instructions = []
        for _ in range(12):
            gate = generator.choice(["H", "S", "CX", "M", "M !", "MX", "MY", "R", "RX"])
            if gate == "CX":
                first, second = generator.sample(range(3), 2)
                instructions.append(f"CX {first} {second}")
            else:
                instructions.append(
                    f"{gate.rstrip()} {generator.randrange(3)}".replace("! ", "!")
                )
        circuit_text = "\n".join(instructions)
        action = _analyze("""
            CODE Q3 [[3,3]] { LOGICAL X0 Z0 LOGICAL X1 Z1 LOGICAL X2 Z2 }
            GADGET G { INPUT Q3 0 1 2
        """ + circuit_text + "\n OUTPUT Q3 0 1 2 }")
        circuit = stim.Circuit(circuit_text)
        flows = (
            *action.mapping_flows,
            *action.observable_flows,
            *action.stabilizer_flows,
            *action.measurement_checks,
        )
        rows = []
        for flow in flows:
            assert circuit.has_flow(
                stim.Flow(
                    input=stim_pauli(flow.input_pauli),
                    output=stim_pauli(flow.output_pauli),
                    measurements=flow.measurements,
                )
            ), (circuit_text, flow)
            rows.append(
                bits(
                    flow.input_pauli,
                    flow.output_pauli,
                    flow.measurements,
                    circuit.num_measurements,
                )
            )
        oracle_rows = [
            bits(
                sparse_pauli(flow.input_copy()),
                sparse_pauli(flow.output_copy()),
                flow.measurements_copy(),
                circuit.num_measurements,
            )
            for flow in circuit.flow_generators()
        ]
        assert (
            rank(BitMatrix(rows))
            == rank(BitMatrix(oracle_rows))
            == rank(BitMatrix(rows + oracle_rows))
        )
