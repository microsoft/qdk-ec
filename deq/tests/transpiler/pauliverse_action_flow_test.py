import pytest

stim = pytest.importorskip("stim")
from binar import BitMatrix, rank
from paulimer import SparsePauli

from deq.circuit.parser import parse
from deq.transpiler.circuits.lowering import build_decomposed_body, flatten_body
from deq.transpiler.actions.flows import circuit_flows
from deq.transpiler.circuits.metadata import sparse_pauli_to_symplectic


def _decomposed_body(circuit: stim.Circuit):
    gadget = parse(f"GADGET G {{\n{circuit}\n}}").definitions[0]
    return build_decomposed_body(flatten_body(gadget.body))


def _to_stim_pauli(pauli: SparsePauli, num_qubits: int) -> stim.PauliString:
    result = stim.PauliString(num_qubits)
    for qubit in pauli.support:
        result[qubit] = pauli[qubit]
    result.sign = pauli.phase
    return result


def _stim_pauli_to_symplectic(pauli: stim.PauliString, num_qubits: int) -> list[bool]:
    values = [pauli[qubit] if qubit < len(pauli) else 0 for qubit in range(num_qubits)]
    return [value in {1, 2} for value in values] + [value in {2, 3} for value in values]


@pytest.mark.parametrize(
    "circuit_text",
    [
        "I 0",
        "H 0",
        "S_DAG 0",
        "SQRT_Y 0",
        "CX 0 1",
        "CZ 0 1",
        "SWAP 0 1",
        "ISWAP 0 1",
        "M 0",
        "M !0",
        "MY 0",
        "MXX 0 1",
        "MPP X0*Y1 Z2",
        "R 0",
        "RX 0",
        "MR 0",
        "MRY 0",
        "H 0\nM 0\nCX rec[-1] 1",
        "M 0\nM 0",
        "MPAD 0 1\nI 0",
        "SPP X0*Y1",
        "R 0 1\nM !0\nCX rec[-1] 1\nM 1",
        "MPAD 1\nR 0\nCX rec[-1] 0\nM 0",
        "MPAD 0 1\nR 0 1\nCX rec[-1] 0\nCZ rec[-2] 1\nM 0 1",
        "RX 0\nM !0\nR 1\nCY rec[-1] 1\nMX 1",
        "MPAD 1\nR 0\nCX rec[-1] 0\nM 0\nR 0\nCX rec[-2] 0\nM 0",
        "C_XYZ 0 1",
        "H_YZ 0",
        "CY 0 1",
        "SQRT_YY 0 1",
        "MYY 0 1",
        "MPP Y0*Y1",
        "M !0\nM !0",
    ],
)
def test_action_flows_span_stim_flows(circuit_text: str) -> None:
    circuit = stim.Circuit(circuit_text)
    num_qubits = circuit.num_qubits
    action_flows = circuit_flows(_decomposed_body(circuit), num_qubits)
    reference_circuit = circuit.copy()
    reference_circuit.append("I", range(num_qubits))

    for action_flow in action_flows:
        flow = stim.Flow(
            input=_to_stim_pauli(action_flow.input_pauli, num_qubits),
            output=_to_stim_pauli(action_flow.output_pauli, num_qubits),
            measurements=action_flow.measurements,
        )
        assert reference_circuit.has_flow(flow), flow

    action_rows = [
        sparse_pauli_to_symplectic(flow.input_pauli, num_qubits)
        + sparse_pauli_to_symplectic(flow.output_pauli, num_qubits)
        + [index in flow.measurements for index in range(circuit.num_measurements)]
        for flow in action_flows
    ]
    stim_flows = reference_circuit.flow_generators()
    stim_rows = [
        _stim_pauli_to_symplectic(flow.input_copy(), num_qubits)
        + _stim_pauli_to_symplectic(flow.output_copy(), num_qubits)
        + [
            index in flow.measurements_copy()
            for index in range(circuit.num_measurements)
        ]
        for flow in stim_flows
    ]

    action_rank = rank(BitMatrix(action_rows))
    stim_rank = rank(BitMatrix(stim_rows))
    combined_rank = rank(BitMatrix(action_rows + stim_rows))
    assert action_rank == len(action_flows)
    assert stim_rank == len(stim_flows)
    assert action_rank == stim_rank == combined_rank
