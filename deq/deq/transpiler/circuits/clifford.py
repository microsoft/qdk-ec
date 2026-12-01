"""Signed Clifford-tableau elimination and verified gate synthesis."""

from paulimer import CliffordUnitary, UnitaryOpcode
from deqagram import Instruction, QubitTarget

_OPCODES = {
    "H": UnitaryOpcode.Hadamard,
    "S": UnitaryOpcode.SqrtZ,
    "S_DAG": UnitaryOpcode.SqrtZInv,
    "CX": UnitaryOpcode.ControlledX,
    "SWAP": UnitaryOpcode.Swap,
    "X": UnitaryOpcode.X,
    "Z": UnitaryOpcode.Z,
}


_INVERSES = {"S": "S_DAG", "S_DAG": "S"}


def synthesize_clifford(clifford: CliffordUnitary) -> list[Instruction]:
    """Eliminate signed X/Z image pairs, then reverse the reduction circuit.

    Gates fixing earlier image pairs reduce the next pair to +X and +Z.
    Signs are eliminated with Paulis. Global phase is not part of the tableau.
    The returned sequence is replayed and compared exactly, including signs.
    """
    if not clifford.is_valid:
        raise ValueError("Clifford synthesis requires a valid signed tableau")
    count = clifford.qubit_count
    work = clifford * CliffordUnitary.identity(count)
    reductions: list[tuple[str, tuple[int, ...]]] = []

    def apply(name: str, *targets: int) -> None:
        work.left_mul(_OPCODES[name], targets)
        reductions.append((name, targets))

    for index in range(count):
        for target in range(index, count):
            character = work.image_x(index)[target]
            if character == "Z":
                apply("H", target)
            elif character == "Y":
                apply("S_DAG", target)
        pivot = next(
            target
            for target in range(index, count)
            if work.image_x(index)[target] == "X"
        )
        if pivot != index:
            apply("SWAP", index, pivot)
        for target in range(index + 1, count):
            if work.image_x(index)[target] == "X":
                apply("CX", index, target)
        if work.image_x(index).phase == -1:
            apply("Z", index)

        if work.image_z(index)[index] == "Y":
            apply("H", index)
            apply("S", index)
            apply("H", index)
        for target in range(index + 1, count):
            character = work.image_z(index)[target]
            if character == "X":
                apply("H", target)
            elif character == "Y":
                apply("S_DAG", target)
                apply("H", target)
            if work.image_z(index)[target] == "Z":
                apply("CX", target, index)
        if work.image_z(index).phase == -1:
            apply("X", index)
    if not work.is_identity:
        raise RuntimeError(
            "Clifford synthesis did not reduce the signed tableau to identity"
        )

    result = []
    replay = CliffordUnitary.identity(count)
    for name, targets in reversed(reductions):
        inverse = _INVERSES.get(name, name)
        replay.left_mul(_OPCODES[inverse], targets)
        result.append(
            Instruction(inverse, targets=[QubitTarget(target) for target in targets])
        )
    if replay != clifford:
        raise RuntimeError(
            "Clifford synthesis failed signed-tableau replay verification"
        )
    return result
