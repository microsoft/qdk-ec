import pytest

from paulimer import Circuit, CliffordUnitary, SparsePauli, UnitaryOpcode, action_of


def test_unitary_action_has_choi_generators() -> None:
    circuit = Circuit()
    circuit.apply_unitary(UnitaryOpcode.Hadamard, [0])

    action = action_of(circuit, [0], [0])

    assert action.input_qubits == [0]
    assert action.output_qubits == [0]
    assert action.outcome_count == 0
    assert action.observables == []
    assert action.stabilizers == []
    assert len(action.signed_choi_state_stabilizers) == 2
    assert all(
        signed.sign_support() == [] for signed in action.signed_choi_state_stabilizers
    )


def test_measurement_action_tracks_outcome_sign() -> None:
    circuit = Circuit()
    outcome = circuit.measure(SparsePauli.z(0))

    action = circuit.action([0], [0])

    assert outcome == 0
    assert action.outcome_count == 1
    assert action.outcome_matrix.shape == (1, 1)
    assert action.outcome_matrix[0, 0]
    assert not action.outcome_shift[0]
    assert action.signed_observables[0].pauli == SparsePauli.z(0)
    assert action.signed_observables[0].sign_support() == [0]
    assert action.signed_stabilizers[0].pauli == SparsePauli.z(0)
    assert action.signed_stabilizers[0].sign_support() == [0]


def test_action_rejects_entangled_auxiliary_qubit() -> None:
    circuit = Circuit()
    circuit.apply_unitary(UnitaryOpcode.Hadamard, [0])
    circuit.apply_unitary(UnitaryOpcode.ControlledX, [0, 1])

    with pytest.raises(ValueError, match="AuxiliaryQubitsEntangled"):
        circuit.action([], [0])


def test_action_exposes_deterministic_outcome_shift() -> None:
    circuit = Circuit()
    circuit.measure(-SparsePauli.identity())

    action = circuit.action([], [])

    assert action.outcome_matrix.shape == (1, 0)
    assert action.outcome_shift[0]


@pytest.mark.parametrize(
    "record",
    [
        lambda circuit: circuit.apply_unitary(UnitaryOpcode.Hadamard, []),
        lambda circuit: circuit.apply_unitary(UnitaryOpcode.ControlledX, [0, 0]),
        lambda circuit: circuit.apply_conditional_pauli(SparsePauli.x(0), [0]),
        lambda circuit: circuit.apply_permutation([1], [0]),
        lambda circuit: circuit.apply_permutation([0, 0], [0, 1]),
        lambda circuit: circuit.apply_clifford(CliffordUnitary.identity(2), [0]),
        lambda circuit: circuit.apply_clifford(CliffordUnitary.identity(2), [0, 0]),
        lambda circuit: circuit.measure(SparsePauli("iX0")),
        lambda circuit: circuit.apply_pauli_exp(SparsePauli("iX0")),
        lambda circuit: circuit.apply_pauli(
            SparsePauli.x(0), controlled_by=SparsePauli.z(0)
        ),
    ],
)
def test_invalid_recording_raises_without_mutating_circuit(record) -> None:
    circuit = Circuit()
    with pytest.raises(ValueError):
        record(circuit)
    assert circuit.instruction_count == circuit.outcome_count == 0
    assert circuit.action([], []).outcome_count == 0


@pytest.mark.parametrize("inputs,outputs", [([0, 0], [0]), ([0], [0, 0])])
def test_action_rejects_repeated_port_qubits(inputs, outputs) -> None:
    with pytest.raises(ValueError, match="distinct"):
        action_of(Circuit(), inputs, outputs)


def test_recording_allows_fresh_qubits_and_repeated_outcome_parities() -> None:
    circuit = Circuit()
    circuit.measure(-SparsePauli.identity())
    random_outcome = circuit.allocate_random_bit()
    assert random_outcome == 1
    circuit.apply_clifford(CliffordUnitary.identity(2), [3, 5])
    circuit.apply_permutation([1, 0], [3, 5])
    circuit.apply_permutation([1, 0], [3, 5])
    circuit.apply_conditional_pauli(SparsePauli.x(3), [random_outcome, random_outcome])
    action = circuit.action([3, 5], [3, 5])
    assert len(action.signed_choi_state_stabilizers) == 4
    assert all(
        not generator.sign_support()
        for generator in action.signed_choi_state_stabilizers
    )
