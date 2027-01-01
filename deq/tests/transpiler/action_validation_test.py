"""Signed Pauli flows and validation of declared ACTION contracts.

The compiler does not accept ACTION blocks yet, so these tests compile each
gadget without its contract and validate the compiled frames directly.
"""

from itertools import product
import random
from types import SimpleNamespace

import pytest
from binar import BitMatrix, rank
from paulimer import SparsePauli
from deqagram import GadgetDefinition, Instruction, QubitTarget, ReadoutStatement

import deq.proto.deq_bin_pb2 as pb
from deq.circuit.parser import DefinitionIndex, parse
from deq.spec.common import bitmatrix_from_sparse
from deq.transpiler.actions import flows as flows_module
from deq.transpiler.actions.flows import (
    PauliFlow,
    Relation,
    _split_signed_choi_pauli,
    binary_matrix,
    circuit_flows,
    combine_relations,
    logical_representative,
    project_flows,
    record_kernel,
    relation_sign,
)
from deq.transpiler.actions.validation import (
    _choi,
    _complete_measurement_rank,
    automatic_readouts,
    synthesize_action,
    validate_compiled_action,
)
from deq.transpiler.circuits.lowering import build_decomposed_body, flatten_body
from deq.transpiler.circuits.metadata import sparse_pauli_to_symplectic
from deq.transpiler.jit_library_builder import build_jit_library
from deq.transpiler.jit_noise_builder import resolve_propagations
from deq.transpiler.jit_transpiler import PortColumnLayout
from deq.transpiler.loss.model_none import NoLossModel

CODES = """
CODE Q [[1,1]] { LOGICAL X0 Z0 }
CODE QY [[1,1]] { LOGICAL Y0 Z0 }
CODE Q2 [[2,2]] { LOGICAL X0 Z0 LOGICAL X1 Z1 }
CODE Gauge [[2,1]] { LOGICAL X0 Z0 }
CODE Rep [[3,1]] { STABILIZER Z0*Z1 STABILIZER Z1*Z2 LOGICAL X0*X1*X2 Z0 }
CODE Rep2 [[2,1]] { STABILIZER Z0*Z1 LOGICAL X0*X1 Z0 }
"""
TELEPORT = "INPUT Q 0 R 1 CX 0 1 MX 0 READOUT M0 OUTPUT Q 1"
RANDOM_READOUT = "INPUT Q 0 R 1 MX 1 OUTPUT Q 0"
SYNDROME = "INPUT Rep 0 1 2 R 3 CX 0 3 CX 1 3 M 3 READOUT M0 OUTPUT Rep 0 1 2"


def _definitions(source):
    definitions = DefinitionIndex.from_file(parse(CODES + source))
    return definitions.gadgets["G"], dict(definitions.codes)


def _compiled(body):
    library = build_jit_library(
        parse(CODES + f"GADGET G {{ {body} }}"), loss_model=NoLossModel()
    )
    return library.gadget_types[0].base


def _contract(body, action, *, compiled_body=None):
    gadget, codes = _definitions(f"GADGET G {{ {body} }} ACTION {{ {action} }}")
    return gadget, codes, _compiled(compiled_body or body)


def _entries(matrix):
    return matrix.rows, matrix.cols, set(zip(matrix.i, matrix.j))


def _propagations(gadget, codes):
    """Resolve PROPAGATE rows; the tests reference no measurement records."""
    return resolve_propagations(
        gadget,
        codes,
        input_ports=gadget.input_ports,
        output_ports=gadget.output_ports,
        input_layout=PortColumnLayout(gadget.input_ports, codes),
        input_virtual_count=0,
        ov_start=0,
    )


def _synthesize_free_rows(gadget, codes, compiled, readouts=None):
    """Clear the logical output rows that PROPAGATE does not pin, then synthesize."""
    propagations = _propagations(gadget, codes)
    cleared = PortColumnLayout(gadget.output_ports, codes).logical_columns - set(
        propagations
    )

    def without_cleared_rows(matrix):
        return bitmatrix_from_sparse(
            {
                (row, column)
                for row, column in zip(matrix.i, matrix.j)
                if row not in cleared
            },
            rows=matrix.rows,
            cols=matrix.cols,
        )

    return synthesize_action(
        gadget,
        codes,
        compiled.readouts if readouts is None else readouts,
        compiled.readout_propagation,
        without_cleared_rows(compiled.correction_propagation),
        without_cleared_rows(compiled.physical_correction),
        compiled.logical_correction,
        propagations,
    )


def _flows(text):
    gadget = parse(f"GADGET G {{ {text} }}").definitions[0]
    body = build_decomposed_body(flatten_body(gadget.body))
    return circuit_flows(body, body.qubit_count)


# ── Flow algebra ─────────────────────────────────────────────────────


def test_binary_matrix_keeps_its_columns_without_rows():
    assert binary_matrix([], 3).shape == (0, 3)
    assert binary_matrix([[True, False]], 5).shape == (1, 2)


def test_sparse_pauli_to_symplectic_orders_x_bits_before_z_bits():
    pauli = SparsePauli({0: "X", 1: "Y", 2: "Z"})
    assert sparse_pauli_to_symplectic(pauli, 3) == [1, 1, 0, 0, 1, 1]
    assert sparse_pauli_to_symplectic(-pauli, 4) == [1, 1, 0, 0, 0, 1, 1, 0]


def test_sparse_pauli_to_symplectic_ignores_qubits_outside_the_register():
    pauli = SparsePauli({1: "Z", 2: "X", 3: "Y"})
    assert sparse_pauli_to_symplectic(pauli, 2) == [0, 0, 0, 1]


@pytest.mark.parametrize(
    "text,expected",
    [
        ("", []),
        ("MPAD 0", [PauliFlow(SparsePauli.identity(), SparsePauli.identity(), (0,))]),
        (
            "MPAD 1 0",
            [
                PauliFlow(SparsePauli.identity(), -SparsePauli.identity(), (0,)),
                PauliFlow(SparsePauli.identity(), SparsePauli.identity(), (1,)),
            ],
        ),
        ("R 0", [PauliFlow(SparsePauli.identity(), SparsePauli.z(0), ())]),
        (
            "M 0",
            [
                PauliFlow(SparsePauli.z(0), SparsePauli.identity(), (0,)),
                PauliFlow(SparsePauli.identity(), SparsePauli.z(0), (0,)),
            ],
        ),
        (
            "H 0",
            [
                PauliFlow(SparsePauli.x(0), SparsePauli.z(0), ()),
                PauliFlow(SparsePauli.z(0), SparsePauli.x(0), ()),
            ],
        ),
        (
            "S 0",
            [
                PauliFlow(SparsePauli.x(0), SparsePauli.y(0), ()),
                PauliFlow(SparsePauli.z(0), SparsePauli.z(0), ()),
            ],
        ),
    ],
)
def test_circuit_flows_form_a_signed_basis(text, expected):
    assert _flows(text) == expected


@pytest.mark.parametrize(
    "text,flow",
    [
        ("S 0", (SparsePauli.y(0), -SparsePauli.x(0), ())),
        ("H 0", (SparsePauli.y(0), -SparsePauli.y(0), ())),
        ("X 0", (SparsePauli.z(0), -SparsePauli.z(0), ())),
        ("RX 0\nMX 0", (SparsePauli.identity(), SparsePauli.identity(), (0,))),
        ("M !0", (SparsePauli.z(0), -SparsePauli.identity(), (0,))),
    ],
)
def test_circuit_flows_span_signed_relations(text, flow):
    def normalized(input_pauli, output_pauli, measurements):
        """Remove a common phase so the input Pauli has phase +1."""
        while input_pauli.phase != 1:
            input_pauli *= SparsePauli("i")
            output_pauli *= SparsePauli("i")
        return str(input_pauli), str(output_pauli), tuple(sorted(measurements))

    flows = _flows(text)
    spans = set()
    for mask in product([False, True], repeat=len(flows)):
        input_pauli = SparsePauli.identity()
        output_pauli = SparsePauli.identity()
        measurements: set[int] = set()
        for selected, candidate in zip(mask, flows):
            if selected:
                input_pauli *= candidate.input_pauli
                output_pauli *= candidate.output_pauli
                measurements.symmetric_difference_update(candidate.measurements)
        spans.add(normalized(input_pauli, output_pauli, measurements))
    assert normalized(*flow) in spans


def test_hidden_reset_outcomes_are_eliminated_from_flows():
    flows = _flows("H 0\nM 0\nR 0\nCX rec[-1] 0")
    assert all(set(flow.measurements) <= {0} for flow in flows)
    assert PauliFlow(SparsePauli.identity(), SparsePauli.z(0), (0,)) in flows


def test_projection_maps_flows_to_logical_columns():
    basis = [SparsePauli.x(0), SparsePauli.z(0)]
    relations = project_flows(_flows("H 0"), basis, basis, 1)
    assert sorted(
        (sorted(relation.inputs), sorted(relation.outputs)) for relation in relations
    ) == [([0], [1]), ([1], [0])]


def test_projection_omits_flows_outside_the_declared_bases():
    relations = project_flows(_flows("M 0"), [SparsePauli.x(0)], [SparsePauli.x(0)], 1)
    assert [
        (relation.inputs, relation.outputs, relation.flow.measurements)
        for relation in relations
    ] == []


def test_record_kernel_eliminates_unretained_measurements():
    kernel = record_kernel([{0}, {0, 1}], [{1}], 2)
    assert [list(row) for row in kernel.rows] == [[True, True, True]]
    assert record_kernel([], [], 0).shape == (0, 0)
    assert record_kernel([set()], [set(), set()], 0).shape == (3, 3)


@pytest.mark.parametrize(
    "choi,expected",
    [
        (SparsePauli({0: "Y", 1: "Y", 2: "X"}), (SparsePauli("YY"), SparsePauli("X"))),
        (SparsePauli({0: "Y", 2: "Z"}), (-SparsePauli("Y"), SparsePauli("Z"))),
        (-SparsePauli({0: "X", 1: "Z", 3: "Y"}), (SparsePauli("XZ"), -SparsePauli("IY"))),
    ],
)
def test_choi_stabilizers_split_into_transposed_input_flows(choi, expected):
    assert _split_signed_choi_pauli(choi, 2) == expected


def test_choi_stabilizers_must_have_real_phases():
    with pytest.raises(RuntimeError, match="non-real Choi stabilizer phase"):
        _split_signed_choi_pauli(SparsePauli("i") * SparsePauli.x(0), 1)


def test_measurement_checks_take_the_parity_of_fixed_outcomes(monkeypatch):
    action = SimpleNamespace(
        signed_choi_state_stabilizers=[],
        outcome_matrix=BitMatrix([[True], [True], [True]]),
        outcome_shift=[True, True, True],
    )
    monkeypatch.setattr(flows_module, "action_of", lambda *_: action)
    flows = _flows("M 0 M 0 M 0")
    assert len(flows) == 2
    for flow in flows:
        assert flow.input_pauli == flow.output_pauli == SparsePauli.identity()
        assert len(flow.measurements) == 2


def test_combined_relations_add_their_columns_and_flows():
    first = Relation(
        frozenset({0, 1}),
        frozenset({2}),
        PauliFlow(SparsePauli.x(0), SparsePauli.z(1), (0, 1)),
    )
    second = Relation(
        frozenset({1}),
        frozenset({2, 3}),
        PauliFlow(SparsePauli.z(0), SparsePauli.x(1), (1, 2)),
    )
    combined = combine_relations([first, second, first], [0, 1])
    assert combined == Relation(
        frozenset({0}),
        frozenset({3}),
        PauliFlow(SparsePauli.x(0) * SparsePauli.z(0), SparsePauli.z(1) * SparsePauli.x(1), (0, 2)),
    )
    assert combine_relations([first], []) == Relation(
        frozenset(), frozenset(), PauliFlow(SparsePauli.identity(), SparsePauli.identity(), ())
    )


@pytest.mark.parametrize(
    "inputs,outputs,input_count,expected",
    [
        ({0}, set(), 2, SparsePauli.x(0)),
        ({1}, set(), 2, SparsePauli.z(0)),
        ({0, 1}, set(), 2, -SparsePauli.y(0)),
        (set(), {0}, 2, SparsePauli.x(1)),
        (set(), {0, 1}, 2, SparsePauli.y(1)),
        ({2, 3}, {1, 2}, 4, -SparsePauli({1: "Y", 2: "Z", 3: "X"})),
        ({0, 3}, {0, 1}, 4, SparsePauli({0: "X", 1: "Z", 2: "Y"})),
        (set(), {0, 1, 3}, 0, SparsePauli({0: "Y", 1: "Z"})),
    ],
)
def test_choi_encoding_transposes_input_y(inputs, outputs, input_count, expected):
    assert _choi(frozenset(inputs), frozenset(outputs), input_count) == expected


def test_logical_representative_uses_hermitian_y():
    basis = [SparsePauli.x(0), SparsePauli.z(0)]
    assert logical_representative(frozenset({0, 1}), basis, [(0, 1)]) == SparsePauli.y(0)
    assert logical_representative(frozenset({1}), basis, [(0, 1)]) == SparsePauli.z(0)
    assert logical_representative(frozenset(), basis, [(0, 1)]) == SparsePauli.identity()


def test_relation_sign_compares_logical_and_physical_phases():
    basis = [SparsePauli.x(0), SparsePauli.z(0)]
    pairs = [(0, 1)]

    def sign(input_pauli, output_pauli, inputs, outputs):
        relation = Relation(
            frozenset(inputs), frozenset(outputs), PauliFlow(input_pauli, output_pauli, ())
        )
        return relation_sign(relation, basis, basis, pairs, pairs)

    assert not sign(SparsePauli.x(0), SparsePauli.z(0), {0}, {1})
    assert sign(SparsePauli.x(0), -SparsePauli.z(0), {0}, {1})
    assert sign(-SparsePauli.x(0), SparsePauli.z(0), {0}, {1})
    assert not sign(SparsePauli.y(0), SparsePauli.y(0), {0, 1}, {0, 1})
    assert sign(SparsePauli.y(0), -SparsePauli.y(0), {0, 1}, {0, 1})
    unpaired = Relation(
        frozenset({0, 1}),
        frozenset({0, 1}),
        PauliFlow(SparsePauli.y(0), SparsePauli.y(0), ()),
    )
    assert not relation_sign(unpaired, basis, basis, [], [])


def test_relation_sign_rejects_non_hermitian_phases():
    basis = [SparsePauli.x(0), SparsePauli.z(0)]
    relation = Relation(
        frozenset({0, 1}),
        frozenset(),
        PauliFlow(SparsePauli.y(0), SparsePauli.identity(), ()),
    )
    with pytest.raises(ValueError, match="non-Hermitian relative phase"):
        relation_sign(relation, basis, basis, [], [])


# ── Compiled-contract validation ─────────────────────────────────────


@pytest.mark.parametrize(
    "body,action",
    [
        ("INPUT Q 0 H 0 OUTPUT Q 0", "INPUT Q 0 H 0 OUTPUT Q 0"),
        ("INPUT Q 0 S_DAG 0 OUTPUT Q 0", "INPUT Q 0 S_DAG 0 OUTPUT Q 0"),
        ("INPUT Q 0 SQRT_X 0 OUTPUT Q 0", "INPUT Q 0 SQRT_X 0 OUTPUT Q 0"),
        ("INPUT Q 0 X 0 OUTPUT Q 0", "INPUT Q 0 OUTPUT Q 0"),
        ("INPUT Q2 0 1 CX 0 1 OUTPUT Q2 0 1", "INPUT Q2 0 1 CX 0 1 OUTPUT Q2 0 1"),
        ("INPUT Q 0 R 1 CX 0 1 MX 0 OUTPUT Q 1", "INPUT Q 0 OUTPUT Q 0"),
        (TELEPORT, RANDOM_READOUT),
        (f"{TELEPORT} PROPAGATE OUT0.LZ0 FROM R0", RANDOM_READOUT),
        ("INPUT Q 0 M 0 READOUT M0", "INPUT Q 0 M 0"),
        ("INPUT Q 0 M 0 READOUT M0 FLIP", "INPUT Q 0 X 0 M 0"),
        ("INPUT Rep 0 1 2 M 0 1 2 READOUT M0", "INPUT Rep 0 M 0"),
        ("INPUT Rep 0 1 2 MX 0 1 2 READOUT M0 M1 M2", "INPUT Rep 0 MX 0"),
        (
            "INPUT Q 0 RX 1 M 1 READOUT M0 OUTPUT Q 0",
            "INPUT Q 0 RX 1 M 1 OUTPUT Q 0",
        ),
        ("INPUT Q 0 M 0 RX 1 M 1 PRESELECT rec[-1] 1 READOUT M0", "INPUT Q 0 M 0"),
        ("INPUT Q 0 M 0 RX 1 M 1 PRESELECT M1 0 READOUT M0", "INPUT Q 0 M 0"),
        ("INPUT Q 0 M 0 R 1 M 1 PRESELECT rec[-1] 0 READOUT M0", "INPUT Q 0 M 0"),
        ("INPUT Q 0 R 1 M 1 PRESELECT M0 0 M 0 READOUT M1", "INPUT Q 0 M 0"),
        ("INPUT Q 0 M 0 M 0 READOUT M0 READOUT M1", "INPUT Q 0 M 0 M 0"),
        ("INPUT Rep 0 1 2 OUTPUT Rep 0 1 2", "INPUT Rep 0 OUTPUT Rep 0"),
        ("INPUT Rep 0 1 2 X 0 1 2 OUTPUT Rep 0 1 2", "INPUT Rep 0 OUTPUT Rep 0"),
        (SYNDROME, "INPUT Rep 0 MPAD 0 OUTPUT Rep 0"),
        ("INPUT Rep2 0 1 OUTPUT Rep2 0 1", "INPUT Rep2 0 OUTPUT Rep2 0"),
        (
            "INPUT Rep2 0 1 R 2 CX 0 2 CX 1 2 M 2 READOUT M0 OUTPUT Rep2 0 1",
            "INPUT Rep2 0 MPAD 0 OUTPUT Rep2 0",
        ),
        (
            "INPUT Rep2 0 1 INPUT Q 2 CX 2 0 CX 2 1 OUTPUT Rep2 0 1 OUTPUT Q 2",
            "INPUT Rep2 0 INPUT Q 1 CX 1 0 OUTPUT Rep2 0 OUTPUT Q 1",
        ),
        ("R 0 M 0 READOUT M0", "MPAD 0"),
        ("RX 0 M 0 READOUT M0", "RX 0 M 0"),
        ("INPUT Q 0 X 0 OUTPUT Q 0", "INPUT Q 7 OUTPUT Q 7"),
        (
            "INPUT Q 0 M 0 RX 1 @DECODE_ONLY M 1 @SIMULATE_ONLY M 1 "
            "PRESELECT rec[-1] 0 READOUT M0",
            "INPUT Q 0 M 0",
        ),
        ("RX 0 OUTPUT Q 0", "RX 0 OUTPUT Q 0"),
        (
            "INPUT Gauge 0 1 R 2 CX 0 2 MX 0 OUTPUT Gauge 2 1",
            "INPUT Gauge 0 OUTPUT Gauge 0",
        ),
        ("INPUT QY 0 OUTPUT QY 0", "INPUT QY 0 OUTPUT QY 0"),
        ("INPUT QY 0 H_YZ 0 OUTPUT QY 0", "INPUT QY 0 H 0 OUTPUT QY 0"),
        ("INPUT QY 0 MY 0 READOUT M0", "INPUT QY 0 MX 0"),
        ("INPUT Q 0 X 0 R 1 M 1 READOUT M0 OUTPUT Q 0", "INPUT Q 0 R 1 M 1 OUTPUT Q 0"),
        ("INPUT Gauge 0 1 M 1 CX rec[-1] 0 OUTPUT Gauge 0 1", "INPUT Gauge 0 OUTPUT Gauge 0"),
        ("INPUT Q2 0 1 S_DAG 1 OUTPUT Q2 0 1", "INPUT Q2 0 1 S_DAG 1 OUTPUT Q2 0 1"),
        (
            "INPUT Q2 0 1 INPUT Q 2 C_XYZ 2 OUTPUT Q2 0 1 OUTPUT Q 2",
            "INPUT Q2 0 1 INPUT Q 2 C_XYZ 2 OUTPUT Q2 0 1 OUTPUT Q 2",
        ),
    ],
)
def test_compiled_frames_satisfy_their_action(body, action):
    gadget, codes, compiled = _contract(body, action)
    validate_compiled_action(gadget, codes, compiled)
    correction, physical, readout_propagation, readouts = _synthesize_free_rows(
        gadget, codes, compiled
    )
    assert _entries(correction) == _entries(compiled.correction_propagation)
    assert _entries(physical) == _entries(compiled.physical_correction)
    assert _entries(readout_propagation) == _entries(compiled.readout_propagation)
    assert list(readouts) == list(compiled.readouts)


def _with_frames(compiled, frames):
    correction, physical, readout_propagation, readouts = frames
    result = pb.GadgetType()
    result.CopyFrom(compiled)
    result.correction_propagation.CopyFrom(correction)
    result.physical_correction.CopyFrom(physical)
    result.readout_propagation.CopyFrom(readout_propagation)
    del result.readouts[:]
    result.readouts.extend(readouts)
    return result


@pytest.mark.parametrize(
    "body,action",
    [
        ("INPUT Q 0 M 0 READOUT M0 OUTPUT Q 0", "INPUT Q 0 M 0 CX rec[-1] 0 OUTPUT Q 0"),
        (
            "INPUT Q 0 R 1 M 1 M 0 READOUT M0 READOUT M1 OUTPUT Q 0",
            "INPUT Q 0 R 1 M 1 M 0 CX rec[-1] 0 OUTPUT Q 0",
        ),
        (
            "INPUT Q2 0 1 MPP Y0*Y1 READOUT M0 OUTPUT Q2 0 1",
            "INPUT Q2 0 1 MPP Y0*Y1 CX rec[-1] 1 OUTPUT Q2 0 1",
        ),
    ],
)
def test_feedback_frames_satisfy_their_action(body, action):
    """Synthesis may pick other feedback frames, which must satisfy the action too."""
    gadget, codes, compiled = _contract(body, action)
    validate_compiled_action(gadget, codes, compiled)
    synthesized = _synthesize_free_rows(gadget, codes, compiled)
    validate_compiled_action(gadget, codes, _with_frames(compiled, synthesized))


@pytest.mark.parametrize(
    "body,action,message",
    [
        (
            "INPUT Q 0 H 0 OUTPUT Q 0",
            "INPUT Q 0 OUTPUT Q 0",
            "cannot realize the declared logical channel",
        ),
        (
            "INPUT Q2 0 1 CX 0 1 OUTPUT Q2 0 1",
            "INPUT Q2 0 1 CX 1 0 OUTPUT Q2 0 1",
            "cannot realize the declared logical channel",
        ),
        (
            "INPUT Q 0 X 0 OUTPUT Q 0",
            "INPUT Q 0 X 0 OUTPUT Q 0",
            "no propagation satisfies the declared logical action and READOUTs$",
        ),
        (
            "INPUT Q 0 M 0 READOUT M0",
            "INPUT Q 0 X 0 M 0",
            "would change the compiled readout propagation",
        ),
        (
            "INPUT Q 0 M !0 READOUT M0",
            "INPUT Q 0 M 0",
            "would change the compiled readout propagation",
        ),
        (
            "INPUT Gauge 0 1 M 1 READOUT M0 OUTPUT Gauge 0 1",
            "INPUT Gauge 0 RX 1 M 1 OUTPUT Gauge 0",
            "unspecified input gauge",
        ),
        (
            "INPUT Q 0 M 1 READOUT M0 OUTPUT Q 0",
            "INPUT Q 0 RX 1 M 1 OUTPUT Q 0",
            "uninitialized ancillary state",
        ),
        (
            "INPUT Q 0 @DECODE_ONLY RX 1 M 1 READOUT M0 OUTPUT Q 0",
            "INPUT Q 0 RX 1 M 1 OUTPUT Q 0",
            "uninitialized ancillary state",
        ),
        (
            "INPUT Q 0 M 0 M 1 PRESELECT M1 0 READOUT M0",
            "INPUT Q 0 M 0",
            "uninitialized ancillary state",
        ),
        (
            "INPUT Q 0 M 0 R 1 M 1 PRESELECT rec[-1] 1 READOUT M0",
            "INPUT Q 0 M 0",
            "corrected physical channel differs from ACTION",
        ),
        (
            "INPUT Q 0 R 1 M 1 PRESELECT M0 1 M 0 READOUT M1",
            "INPUT Q 0 M 0",
            "corrected physical channel differs from ACTION",
        ),
        (
            "INPUT Q 0 M 0 RX 1 @DECODE_ONLY M 1 PRESELECT M1 0 @SIMULATE_ONLY MX 1 READOUT M0",
            "INPUT Q 0 M 0",
            "PRESELECT M1 has no preceding outcome",
        ),
        (
            "INPUT Q 0 M 0 RX 1 @DECODE_ONLY M 1 PRESELECT rec[-1] 0 "
            "@SIMULATE_ONLY MX 1 READOUT M0",
            "INPUT Q 0 M 0",
            "corrected physical channel differs from ACTION",
        ),
        (
            "INPUT Q 0 M 0 RX 1 @DECODE_ONLY M 1 PRESELECT rec[-1] 0 "
            "@SIMULATE_ONLY M 1 READOUT M0",
            "INPUT Q 0 M 0",
            "corrected physical channel differs from ACTION",
        ),
        ("RX 0 M 0 READOUT M0", "M 0", "ACTION depends on the state of undeclared"),
        (
            "INPUT Q 0 OUTPUT Q 0",
            "INPUT Q 0 SWAP 0 1 OUTPUT Q 0",
            "ACTION depends on the state of undeclared",
        ),
        (
            "INPUT Q 0 M 0 M 0 READOUT M0 READOUT M1 FLIP",
            "INPUT Q 0 M 0 M 0",
            "would change the compiled readout propagation",
        ),
        (
            "INPUT Q 0 M 0 READOUT M0 OUTPUT Q 0",
            "INPUT Q 0 M 0 X 0 OUTPUT Q 0",
            "no propagation satisfies",
        ),
        (
            "INPUT Q2 0 1 MPP Y0*Y1 READOUT M0 OUTPUT Q2 0 1",
            "INPUT Q2 0 1 MPP Y0*Y1 CX rec[-1] 0 OUTPUT Q2 0 1",
            "no propagation satisfies",
        ),
        (
            "INPUT Q2 0 1 MPP Y0*Y1 READOUT M0 OUTPUT Q2 0 1",
            "INPUT Q2 0 1 MPP X0*X1 OUTPUT Q2 0 1",
            "cannot realize the declared logical channel",
        ),
        (SYNDROME, "INPUT Rep 0 MPAD 1 OUTPUT Rep 0", "would change the compiled"),
        ("RX 0 OUTPUT Q 0", "R 0 OUTPUT Q 0", "cannot realize"),
        ("OUTPUT Q 0", "R 0 OUTPUT Q 0", "cannot realize"),
        ("INPUT QY 0 MY 0 READOUT M0", "INPUT QY 0 M 0", "cannot realize"),
        ("INPUT QY 0 H_YZ 0 OUTPUT QY 0", "INPUT QY 0 OUTPUT QY 0", "cannot realize"),
        (
            "INPUT Q 0 @SIMULATE_ONLY T 0 OUTPUT Q 0",
            "INPUT Q 0 OUTPUT Q 0",
            "non-Clifford instruction 'T'",
        ),
        (
            "INPUT Q 0 M 0 READOUT M0",
            "INPUT Q 0",
            "0 logical measurements require 0 READOUTs, got 1",
        ),
        (
            "INPUT Q 0 T 0 OUTPUT Q 0",
            "INPUT Q 0 OUTPUT Q 0",
            "non-Clifford instruction 'T' is not supported with ACTION; mark the gadget "
            r"\(for a COMPOSE, its gadgets\) with @CLIFFORD_PROXY if it prepares a magic state by rotations of pi/4, "
            "or else omit ACTION",
        ),
        (
            "INPUT Q 0 OUTPUT Q 0",
            "INPUT Q 0 U3(0.1, 0.2, 0.3) 0 OUTPUT Q 0",
            "non-Clifford instruction 'U3' is not supported with ACTION",
        ),
    ],
)
def test_compiled_frames_that_violate_their_action_are_rejected(body, action, message):
    gadget, codes, compiled = _contract(body, action)
    with pytest.raises(ValueError, match=message):
        validate_compiled_action(gadget, codes, compiled)


@pytest.mark.parametrize(
    "body,action,message",
    [
        (
            "INPUT Q 0 OUTPUT Q 0",
            "INPUT Q2 0 1 OUTPUT Q 0",
            "INPUT codes and port order must match the gadget",
        ),
        (
            "INPUT Q 0 OUTPUT Q 0",
            "INPUT Q 0 M 0",
            "OUTPUT codes and port order must match the gadget",
        ),
        ("INPUT Q 0 OUTPUT Q 0", "INPUT Q 0 1 OUTPUT Q 0", "INPUT Q needs 1 logical"),
        ("INPUT Q 0 OUTPUT Q 0", "INPUT Q 0 OUTPUT Q 0 1", "OUTPUT Q needs 1 logical"),
        (
            "INPUT Q 0 INPUT Q 1 OUTPUT Q 0 OUTPUT Q 1",
            "INPUT Q 0 INPUT Q 0 OUTPUT Q 0 OUTPUT Q 1",
            "INPUT logical qubit indices must be disjoint",
        ),
        (
            "INPUT Q 0 VIRTUAL OUT0.LX0 OUTPUT Q 0",
            "INPUT Q 0 OUTPUT Q 0",
            "cannot be combined with VIRTUAL or CONDITIONAL",
        ),
        (
            "INPUT Q 0 OUTPUT Q 0",
            "INPUT Q 0 X_ERROR(0.1) 0 OUTPUT Q 0",
            r"ACTION does not support X_ERROR\(0.1\) 0",
        ),
        ("INPUT Q 0 OUTPUT Q 0", "INPUT Q 0 TICK OUTPUT Q 0", "does not support TICK"),
        (
            "INPUT Q 0 OUTPUT Q 0",
            "INPUT Q 0 @DECODE_ONLY H 0 OUTPUT Q 0",
            "does not support H 0",
        ),
        (
            "INPUT Q 0 OUTPUT Q 0",
            "INPUT Q 0 @SIMULATE_ONLY H 0 OUTPUT Q 0",
            "does not support H 0",
        ),
        (
            "INPUT Q 0 OUTPUT Q 0",
            "INPUT Q 0 M(0.1) 0 OUTPUT Q 0",
            "ACTION instructions must be noiseless",
        ),
    ],
)
def test_malformed_actions_are_rejected(body, action, message):
    gadget, codes, compiled = _contract(
        body, action, compiled_body=body.replace(" VIRTUAL OUT0.LX0", "")
    )
    with pytest.raises(ValueError, match=message):
        validate_compiled_action(gadget, codes, compiled)


def test_actions_allow_repeat_blocks():
    gadget, codes, compiled = _contract(
        "INPUT Q 0 OUTPUT Q 0", "INPUT Q 0 REPEAT 2 { H 0 } OUTPUT Q 0"
    )
    validate_compiled_action(gadget, codes, compiled)


def test_actions_are_validated_as_definitions():
    gadget, codes, compiled = _contract(
        "INPUT Q 0 OUTPUT Q 0", "INPUT Q 0 OUTPUT Q 0 H 0"
    )
    with pytest.raises(SyntaxError, match="GADGET 'G ACTION'"):
        validate_compiled_action(gadget, codes, compiled)


CLIFFORD_GATES = ["H", "S", "S_DAG", "SQRT_X", "SQRT_Y_DAG", "C_XYZ", "H_YZ", "X", "Y"]
PAIR_GATES = ["CX", "CY", "CZ", "SWAP", "ISWAP", "XCZ", "SQRT_XX"]


@pytest.mark.parametrize("seed", range(24))
def test_default_frames_of_random_cliffords_match_their_pauli_corrected_action(seed):
    """The compiled frame of a unitary body is its logical Pauli correction.

    Rows ``2i`` and ``2i + 1`` flip the logical Z and X frames of qubit ``i``.
    """
    generator = random.Random(seed)
    gates = []
    for _ in range(8):
        if generator.random() < 0.5:
            gates.append(f"{generator.choice(CLIFFORD_GATES)} {generator.randrange(3)}")
        else:
            first, second = generator.sample(range(3), 2)
            gates.append(f"{generator.choice(PAIR_GATES)} {first} {second}")
    inputs, outputs = "INPUT Q2 0 1 INPUT Q 2", "OUTPUT Q2 0 1 OUTPUT Q 2"
    body = f"{inputs} {' '.join(gates)} {outputs}"
    compiled = _compiled(body)
    frame = compiled.correction_propagation
    correction = " ".join(
        f"{'X' if row % 2 else 'Z'} {row // 2}"
        for row, column in zip(frame.i, frame.j)
        if column == frame.cols - 1
    )
    error = f"{generator.choice('XYZ')} {generator.randrange(3)}"

    def check(extra):
        gadget, codes = _definitions(
            f"GADGET G {{ {body} }} ACTION {{ {inputs} {' '.join(gates)} "
            f"{correction} {extra} {outputs} }}"
        )
        validate_compiled_action(gadget, codes, compiled)

    check("")
    with pytest.raises(ValueError, match="no propagation satisfies"):
        check(error)


# ── Frame synthesis ──────────────────────────────────────────────────


@pytest.mark.parametrize("gate", ["X", "S", "H_YZ"])
def test_synthesis_absorbs_pauli_frames_into_the_declared_action(gate):
    """Default inference treats these gates as their Pauli-conjugate variants."""
    gadget, codes, compiled = _contract(
        f"INPUT Q 0 {gate} 0 OUTPUT Q 0", f"INPUT Q 0 {gate} 0 OUTPUT Q 0"
    )
    correction, physical, _, _ = _synthesize_free_rows(gadget, codes, compiled)
    constant = compiled.correction_propagation.cols - 1
    expected = _entries(compiled.correction_propagation)
    assert any(column == constant for _, column in expected[2])
    assert _entries(correction) == (
        expected[0],
        expected[1],
        {(row, column) for row, column in expected[2] if column != constant},
    )
    assert _entries(physical) == _entries(compiled.physical_correction)


@pytest.mark.parametrize("action,flip", [("INPUT Q 0 M 0", False), ("INPUT Q 0 X 0 M 0", True)])
def test_synthesis_infers_automatic_readouts(action, flip):
    gadget, codes, compiled = _contract(
        "INPUT Q 0 M 0 READOUT AUTO", action, compiled_body="INPUT Q 0 M 0 READOUT M0"
    )
    unresolved = [pb.GadgetType.Readout(tag="R0")]
    _, _, readout_propagation, readouts = _synthesize_free_rows(
        gadget, codes, compiled, unresolved
    )
    assert [list(readout.measurement_indices) for readout in readouts] == [[0]]
    assert readouts[0].tag == "R0"
    flips = {column for _, column in zip(readout_propagation.i, readout_propagation.j)}
    assert (readout_propagation.cols - 1 in flips) == flip
    assert list(unresolved[0].measurement_indices) == []


def test_inferred_readouts_keep_their_metadata():
    gadget, codes, compiled = _contract(
        "INPUT Q 0 M 0 M 0 READOUT AUTO READOUT AUTO",
        "INPUT Q 0 M 0 M 0",
        compiled_body="INPUT Q 0 M 0 M 0 READOUT M0 READOUT M1",
    )
    tagged = pb.GadgetType.Readout(tag="R0")
    tagged.metadata.update({"role": "first"})
    _, _, _, readouts = _synthesize_free_rows(
        gadget, codes, compiled, [tagged, pb.GadgetType.Readout(tag="R1")]
    )
    assert [readout.HasField("metadata") for readout in readouts] == [True, False]
    assert dict(readouts[0].metadata) == {"role": "first"}


@pytest.mark.parametrize(
    "body,action,expected",
    [
        ("RX 0 M 0 M 0 READOUT AUTO READOUT AUTO", "RX 0 M 0 M 0", [[1], [1]]),
        ("RX 0 M 0 M 0 READOUT M0 READOUT AUTO", "RX 0 M 0 M 0", [[0], [1]]),
        ("RX 0 M 0 RX 1 M 1 READOUT AUTO READOUT AUTO", "RX 0 M 0 RX 1 M 1", [[0], [1]]),
        ("RX 0 M 0 M 0 READOUT AUTO READOUT AUTO", "RX 0 M 0 MPAD 0", [[1], []]),
        (
            "INPUT Gauge 0 1 M 1 RX 2 M 2 READOUT AUTO OUTPUT Gauge 0 1",
            "INPUT Gauge 0 RX 1 M 1 OUTPUT Gauge 0",
            [[1]],
        ),
        (
            "INPUT Gauge 0 1 M 1 RX 2 CX 2 1 M 1 READOUT AUTO OUTPUT Gauge 0 1",
            "INPUT Gauge 0 RX 1 M 1 OUTPUT Gauge 0",
            [[1]],
        ),
    ],
)
def test_inferred_readouts_keep_independent_randomness(body, action, expected):
    gadget, codes = _definitions(f"GADGET G {{ {body} }} ACTION {{ {action} }}")
    automatic = automatic_readouts(gadget)
    compiled = _compiled(body.replace("READOUT AUTO", "READOUT M0"))
    unresolved = [
        pb.GadgetType.Readout(tag=readout.tag) if index in automatic else readout
        for index, readout in enumerate(compiled.readouts)
    ]
    synthesized = _synthesize_free_rows(gadget, codes, compiled, unresolved)
    assert [sorted(readout.measurement_indices) for readout in synthesized[3]] == (
        expected
    )
    validate_compiled_action(gadget, codes, _with_frames(compiled, synthesized))


def test_automatic_readout_inference_completes_random_measurements():
    gadget, codes, compiled = _contract(
        "INPUT Q 0 R 1 CX 0 1 MX 0 READOUT AUTO OUTPUT Q 1",
        RANDOM_READOUT,
        compiled_body=TELEPORT,
    )
    correction, physical, _, readouts = _synthesize_free_rows(
        gadget, codes, compiled, [pb.GadgetType.Readout(tag="R0")]
    )
    assert [list(readout.measurement_indices) for readout in readouts] == [[0]]
    assert _entries(correction) == _entries(compiled.correction_propagation)
    assert _entries(physical) == _entries(compiled.physical_correction)


DEPHASE = "RX 1 CZ 1 0 R 1"


@pytest.mark.parametrize(
    "body,action,record",
    [
        ("INPUT Q 0 RX 1 M 1 OUTPUT Q 0", f"INPUT Q 0 {DEPHASE} OUTPUT Q 0", 0),
        (
            "INPUT Gauge 0 1 M 1 RX 2 M 2 OUTPUT Gauge 0 1",
            f"INPUT Gauge 0 {DEPHASE} OUTPUT Gauge 0",
            1,
        ),
    ],
)
def test_free_output_frames_can_absorb_independent_randomness(body, action, record):
    """A random record in the X-sign frame row dephases an otherwise idle qubit."""
    gadget, codes, compiled = _contract(body, action)
    synthesized = _synthesize_free_rows(gadget, codes, compiled)
    assert _entries(synthesized[1])[2] == {(0, record)}
    validate_compiled_action(gadget, codes, _with_frames(compiled, synthesized))
    with pytest.raises(ValueError, match="corrected physical channel differs"):
        validate_compiled_action(gadget, codes, compiled)
    gadget, codes, compiled = _contract("INPUT Q 0 OUTPUT Q 0", f"INPUT Q 0 {DEPHASE} OUTPUT Q 0")
    with pytest.raises(ValueError, match="corrected physical channel differs"):
        _synthesize_free_rows(gadget, codes, compiled)


def test_completion_leaves_frames_that_already_dephase():
    """Measuring logical Z already dephases; neither the gauge nor the coin is needed."""
    gadget, codes, compiled = _contract(
        "INPUT Gauge 0 1 M 1 M 0 RX 2 M 2 OUTPUT Gauge 0 1",
        f"INPUT Gauge 0 {DEPHASE} OUTPUT Gauge 0",
    )
    _, physical, _, _ = _synthesize_free_rows(gadget, codes, compiled)
    assert _entries(physical)[2] == set()


@pytest.mark.parametrize(
    "body,action,expected",
    [
        (
            f"{TELEPORT.replace('M0', 'AUTO')} PROPAGATE OUT0.LZ0 FROM R0",
            RANDOM_READOUT,
            ({(1, 1)}, set(), {(0, 0)}, [[0]]),
        ),
        (
            "INPUT Q 0 R 1 CX 0 1 M 1 READOUT AUTO OUTPUT Q 0",
            "INPUT Q 0 X 0 M 0 X 0 OUTPUT Q 0",
            ({(0, 0), (1, 1)}, set(), {(0, 1), (0, 2)}, [[0]]),
        ),
        (
            "INPUT Q 0 RX 1 M 1 READOUT AUTO OUTPUT Q 0",
            "INPUT Q 0 RX 1 M 1 OUTPUT Q 0",
            ({(0, 0), (1, 1)}, set(), set(), [[0]]),
        ),
        (
            "INPUT Q2 0 1 M 1 READOUT AUTO OUTPUT Q2 0 1",
            "INPUT Q2 0 1 M 1 CX rec[-1] 1 OUTPUT Q2 0 1",
            ({(0, 0), (1, 1), (2, 2)}, {(3, 0)}, {(0, 3)}, [[0]]),
        ),
        (
            "INPUT Q2 0 1 M 0 1 READOUT AUTO READOUT AUTO OUTPUT Q2 0 1",
            "INPUT Q2 0 1 M 0 1 CX rec[-2] 0 rec[-1] 1 OUTPUT Q2 0 1",
            ({(0, 0), (2, 2)}, {(1, 0), (3, 1)}, {(0, 1), (1, 3)}, [[0], [1]]),
        ),
        (
            "INPUT Q2 0 1 INPUT Q 2 MPP Y1*Y2 READOUT AUTO OUTPUT Q2 0 1 OUTPUT Q 2",
            "INPUT Q2 0 1 INPUT Q 2 MPP Y1*Y2 CX rec[-1] 2 OUTPUT Q2 0 1 OUTPUT Q 2",
            (
                {(0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 2), (5, 3), (5, 4)},
                {(2, 0), (3, 0), (4, 0)},
                {(0, 2), (0, 3), (0, 4), (0, 5)},
                [[0]],
            ),
        ),
    ],
)
def test_synthesized_frames_follow_the_declared_circuit(body, action, expected):
    """Free input-frame entries and readout parities are anchored to the ACTION."""
    automatic_count = body.count("READOUT AUTO")
    compiled_body = body
    for index in range(automatic_count):
        compiled_body = compiled_body.replace("READOUT AUTO", f"READOUT M{index}", 1)
    gadget, codes, compiled = _contract(body, action, compiled_body=compiled_body)
    synthesized = _synthesize_free_rows(
        gadget,
        codes,
        compiled,
        [pb.GadgetType.Readout(tag=f"R{index}") for index in range(automatic_count)],
    )
    correction, physical, readout_propagation, readouts = synthesized
    assert (
        _entries(correction)[2],
        _entries(physical)[2],
        _entries(readout_propagation)[2],
        [list(readout.measurement_indices) for readout in readouts],
    ) == expected
    validate_compiled_action(gadget, codes, _with_frames(compiled, synthesized))
    gadget, codes, compiled = _contract(
        "INPUT Gauge 0 1 M 0 M 1 READOUT M0 READOUT AUTO OUTPUT Gauge 0 1",
        "INPUT Gauge 0 M 0 RX 1 M 1 OUTPUT Gauge 0",
        compiled_body="INPUT Gauge 0 1 M 0 M 1 READOUT M0 READOUT M1 OUTPUT Gauge 0 1",
    )
    with pytest.raises(
        ValueError,
        match="^GADGET 'G' ACTION while inferring READOUT AUTO R1: .*input gauge",
    ):
        _synthesize_free_rows(gadget, codes, compiled)


def test_synthesis_errors_without_inference_name_only_the_gadget():
    gadget, codes, compiled = _contract("INPUT Q 0 H 0 OUTPUT Q 0", "INPUT Q 0 OUTPUT Q 0")
    with pytest.raises(ValueError, match="^GADGET 'G' ACTION: physical circuit"):
        _synthesize_free_rows(gadget, codes, compiled)


@pytest.mark.parametrize(
    "propagate",
    [
        "PROPAGATE OUT0.LX0 FROM IN0.LX0",
        "PROPAGATE OUT0.LX0 FROM IN0.LZ0 FLIP",
        "PROPAGATE OUT0.LY0 FROM IN0.LY0",
    ],
)
def test_conflicting_fixed_rows_are_reported(propagate):
    gadget, codes, compiled = _contract(
        f"INPUT Q 0 H 0 OUTPUT Q 0 {propagate}", "INPUT Q 0 H 0 OUTPUT Q 0"
    )
    with pytest.raises(ValueError) as error:
        _synthesize_free_rows(gadget, codes, compiled)
    message = str(error.value)
    line = CODES.count("\n") + 1
    assert message.endswith(f"; fixed rows: {propagate} (line {line})")
    assert message.count("PROPAGATE") == 1


def test_fixed_rows_with_readout_terms_constrain_synthesis():
    gadget, codes, compiled = _contract(
        f"{TELEPORT} PROPAGATE OUT0.LZ0 FROM IN0.LZ0 R0", RANDOM_READOUT
    )
    with pytest.raises(ValueError, match="fixed rows: PROPAGATE OUT0.LZ0 FROM IN0.LZ0 R0"):
        _synthesize_free_rows(gadget, codes, compiled)


def test_fixed_readout_rows_follow_inferred_readout_flips():
    gadget, codes, compiled = _contract(
        "INPUT Q 0 M 0 READOUT AUTO R 0 OUTPUT Q 0 PROPAGATE OUT0.LZ0 FROM R0",
        "INPUT Q 0 X 0 M 0 R 0 OUTPUT Q 0",
        compiled_body="INPUT Q 0 M 0 READOUT M0 R 0 OUTPUT Q 0",
    )
    correction, _, readout_propagation, readouts = _synthesize_free_rows(
        gadget, codes, compiled, [pb.GadgetType.Readout(tag="R0")]
    )
    constant = readout_propagation.cols - 1
    assert [list(readout.measurement_indices) for readout in readouts] == [[0]]
    assert (0, constant) in set(zip(readout_propagation.i, readout_propagation.j))
    assert (0, constant) not in set(zip(correction.i, correction.j))


# ── READOUT AUTO declarations ────────────────────────────────────────


def test_automatic_readouts_are_numbered_among_all_readouts():
    gadget, _ = _definitions(
        "GADGET G { INPUT Q 0 M 0 M 0 READOUT M0 READOUT AUTO } ACTION { INPUT Q 0 M 0 M 0 }"
    )
    assert automatic_readouts(gadget) == [1]


def test_automatic_readouts_require_action():
    gadget = parse("GADGET G { M 0 READOUT AUTO }").definitions[0]
    with pytest.raises(ValueError, match="GADGET 'G': READOUT AUTO requires ACTION"):
        automatic_readouts(gadget)
    assert automatic_readouts(parse("GADGET G { M 0 READOUT M0 }").definitions[0]) == []


def test_automatic_readouts_cannot_be_flipped():
    gadget = GadgetDefinition(
        name="G",
        body=[
            Instruction("M", targets=[QubitTarget(0)]),
            ReadoutStatement(targets=[], flip=True, auto=True),
        ],
        action=[Instruction("M", targets=[QubitTarget(0)])],
    )
    with pytest.raises(ValueError, match="cannot include targets or FLIP"):
        automatic_readouts(gadget)


# ── Randomness-preserving completion ─────────────────────────────────


def test_randomness_completion_matches_exhaustive_small_matrices():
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
    result = _complete_measurement_rank(
        BitMatrix.zeros(rows, columns), BitMatrix.zeros(rows, variables)
    )
    assert result.shape == (variables, columns)
