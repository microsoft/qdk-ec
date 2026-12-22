"""Signed Clifford-tableau synthesis replays every tableau exactly."""

import random

import pytest
from paulimer import CliffordUnitary, UnitaryOpcode

from deq.transpiler.circuits.clifford import synthesize_clifford

OPCODES = {
    "H": UnitaryOpcode.Hadamard,
    "S": UnitaryOpcode.SqrtZ,
    "S_DAG": UnitaryOpcode.SqrtZInv,
    "CX": UnitaryOpcode.ControlledX,
    "SWAP": UnitaryOpcode.Swap,
    "X": UnitaryOpcode.X,
    "Z": UnitaryOpcode.Z,
}


def _replay(instructions, count):
    replay = CliffordUnitary.identity(count)
    for instruction in instructions:
        replay.left_mul(
            OPCODES[instruction.name], [target.index for target in instruction.targets]
        )
    return replay


def test_all_24_single_qubit_cliffords_include_signs():
    pending = [CliffordUnitary.identity(1)]
    seen = set()
    while pending:
        clifford = pending.pop()
        key = str(clifford)
        if key in seen:
            continue
        seen.add(key)
        original = str(clifford)
        circuit = synthesize_clifford(clifford)
        assert _replay(circuit, 1) == clifford
        assert str(clifford) == original
        for opcode in (UnitaryOpcode.Hadamard, UnitaryOpcode.SqrtZ):
            successor = clifford * CliffordUnitary.identity(1)
            successor.left_mul(opcode, [0])
            pending.append(successor)
    assert len(seen) == 24


@pytest.mark.parametrize("count", range(1, 13))
def test_seeded_random_signed_cliffords(count):
    generator = random.Random(7411 + count)
    for _ in range(25):
        clifford = CliffordUnitary.identity(count)
        for _ in range(15 * count):
            choices = ["H", "S", "S_DAG", "X", "Z"]
            if count > 1:
                choices.extend(["CX", "SWAP"])
            name = generator.choice(choices)
            targets = generator.sample(range(count), 2 if name in ("CX", "SWAP") else 1)
            clifford.left_mul(OPCODES[name], targets)
        circuit = synthesize_clifford(clifford)
        assert _replay(circuit, count) == clifford
        assert circuit == synthesize_clifford(clifford)


@pytest.mark.parametrize("count", [0, 1, 6])
def test_identity_needs_no_gates(count):
    assert synthesize_clifford(CliffordUnitary.identity(count)) == []


def test_invalid_tableau_is_rejected():
    with pytest.raises(ValueError, match="valid signed tableau"):
        synthesize_clifford(CliffordUnitary.zero(1))
