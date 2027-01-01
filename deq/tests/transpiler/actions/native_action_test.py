"""ACTIONs of ``@CLIFFORD_PROXY`` gadgets, checked against an independent state-vector simulation."""

import random
from collections.abc import Iterable, Sequence

import numpy as np
import pytest

from deq.circuit.parser import parse
from deq.transpiler.jit_library_builder import build_jit_library

TRIVIAL_CODE = "CODE Trivial [[1,1,1]] { LOGICAL X0 Z0 }\n"
MAGIC = "RX 0 T 0 OUTPUT Trivial 0"
PAULIS = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1, -1])}

Gate = tuple
"""``(name, *qubits)``, ``("CX rec", offset, qubit)``, or a Pauli product as in ``("TPP", {0: "X", 1: "Z"})``."""
Parity = tuple[list[int], bool]
"""Some measurement records, and whether their parity is inverted."""


def text(gate: Gate) -> str:
    name, *targets = gate
    if name.endswith(" rec"):
        return f"{name[:2]} rec[{targets[0]}] {targets[1]}"
    if isinstance(targets[-1], dict):
        return f"{name} " + "*".join(f"{basis}{qubit}" for qubit, basis in targets[-1].items())
    return " ".join(map(str, gate))


# State vectors --------------------------------------------------------------------------------------------------------


def apply_pauli(factors: dict[int, str], state: np.ndarray) -> np.ndarray:
    """Multiply a state, whose first qubit is the most significant bit, by a Pauli product."""
    qubit_count = len(state).bit_length() - 1
    result = state.reshape([2] * qubit_count)
    for qubit, basis in factors.items():
        result = np.moveaxis(np.tensordot(PAULIS[basis], result, (1, qubit)), 0, qubit)
    return result.ravel()


def expectation(factors: dict[int, str], state: np.ndarray) -> float:
    return np.vdot(state, apply_pauli(factors, state)).real


def branches(gates: list[Gate], qubit_count: int) -> list[tuple[list[int], np.ndarray]]:
    """The records and the unnormalized state of every measurement outcome, from the definitions of the gates."""

    def split(factors: dict[int, str], state: np.ndarray) -> list[tuple[int, np.ndarray]]:
        halves = [(outcome, (state + (-1) ** outcome * apply_pauli(factors, state)) / 2) for outcome in (0, 1)]
        return [(outcome, half) for outcome, half in halves if np.linalg.norm(half) > 1e-9]

    def reset(qubit: int, basis: str, state: np.ndarray) -> list[np.ndarray]:
        flip = {qubit: "Z" if basis == "X" else "X"}
        halves = [apply_pauli(flip, half) if outcome else half for outcome, half in split({qubit: basis}, state)]
        sizes = [np.linalg.norm(half) for half in halves]
        if len(halves) == 2 and np.isclose(abs(np.vdot(*halves)), sizes[0] * sizes[1]):
            return [halves[0] * np.hypot(*sizes) / sizes[0]]  # Both outcomes leave the same state.
        return halves

    def unitary(name: str, targets: list, state: np.ndarray) -> np.ndarray:
        if name[0] == "C":
            controlled = apply_pauli({targets[1]: name[1]}, state)
            difference = state - controlled
            return (state + controlled + apply_pauli({targets[0]: "Z"}, difference)) / 2
        if name == "H":
            return (apply_pauli({targets[0]: "X"}, state) + apply_pauli({targets[0]: "Z"}, state)) / np.sqrt(2)
        angle = {"S": np.pi / 4, "T": np.pi / 8}[name[0]] * (-1 if name.endswith("_DAG") else 1)
        axis = targets[0] if isinstance(targets[0], dict) else {targets[0]: "Z"}
        return np.cos(angle) * state - 1j * np.sin(angle) * apply_pauli(axis, state)

    states: list[tuple[list[int], np.ndarray]] = [([], np.eye(1, 2**qubit_count, dtype=complex)[0])]
    for name, *targets in gates:
        if name in ("M", "MX", "MPP"):
            factors = targets[0] if name == "MPP" else {targets[0]: "X" if name == "MX" else "Z"}
            states = [([*records, outcome], half) for records, state in states for outcome, half in split(factors, state)]
        elif name in ("R", "RX"):
            basis = "X" if name == "RX" else "Z"
            states = [(records, half) for records, state in states for half in reset(targets[0], basis, state)]
        elif name.endswith(" rec"):
            flip = {targets[1]: name[1]}
            states = [(records, apply_pauli(flip, state) if records[targets[0]] else state) for records, state in states]
        else:
            states = [(records, unitary(name, targets, state)) for records, state in states]
    return states


def frames_of_state(
    gates: list[Gate],
    action: list[Gate],
    logicals: Sequence[dict[int, str]],
    stabilizers: Sequence[dict[int, str]],
    checks: Sequence[Parity],
    qubit_count: int,
) -> list[set[int]]:
    """All frames in which every single outcome leaves the logical qubit in the pure state of a one-qubit ACTION.

    ``logicals`` are X, Y and Z of the logical qubit. ``checks`` tell the value of each of the ``stabilizers``.
    """
    [(_, ideal)] = branches(action, 1)
    wanted = np.array([expectation({0: basis}, ideal) for basis in "XYZ"])
    y_sign = -1 if len(logicals[1]) % 4 == 3 else 1  # i X^n Z^n = -Y^n for n = 3 modulo 4.
    outcomes = [(records, state / np.linalg.norm(state)) for records, state in branches(gates, qubit_count)]
    for records, state in outcomes:
        for factors, (members, is_flipped) in zip(stabilizers, checks, strict=True):
            sign = (-1) ** (sum(records[member] for member in members) + is_flipped)
            if not np.isclose(expectation(factors, state), sign):
                return []
    found = [np.array([expectation(factors, state) for factors in logicals]) * (1, y_sign, 1) for _, state in outcomes]
    signs = {(): (1, 1, 1), (0,): (-1, -1, 1), (1,): (1, -1, -1), (0, 1): (-1, 1, -1)}
    return [set(frame) for frame, sign in signs.items() if all(np.allclose(wanted * sign, vector) for vector in found)]


# Decisions ------------------------------------------------------------------------------------------------------------


def compile_gadget(body: str, action: str | None = None, codes: str = TRIVIAL_CODE) -> tuple[set[int], list[Parity]]:
    """Return the noiseless Pauli frame of the output, and the checks that tell the values of its stabilizers."""
    suffix = "" if action is None else f" ACTION {{ {action} }}"
    [gadget] = build_jit_library(parse(f"{codes} @CLIFFORD_PROXY GADGET G {{ {body} }}{suffix}")).gadget_types
    checks = [
        ([measurement.measurement_index for measurement in check.measurements], check.base.naturally_flipped)
        for check in gadget.unfinished_checks
    ]
    return set(gadget.base.correction_propagation.i), checks


STATES: list[list[Gate]] = [
    [("RX", 0), *gates]
    for gates in (
        [("T", 0)],
        [("T_DAG", 0)],
        [("S", 0), ("T", 0)],
        [("H", 0), ("T", 0)],
        [("S", 0)],
        [],
        [("T", 0), ("H", 0)],
        [("T", 0), ("T", 0)],
        [("TPP", {0: "Y"})],
        [("T", 0), ("H", 0), ("T", 0)],
        [("T", 0), ("H", 0), ("T_DAG", 0)],
        [("T", 0), ("H", 0), ("T", 0), ("H", 0), ("T", 0)],
    )
]


def decide(
    gates: list[Gate],
    action: list[Gate],
    port: str,
    qubit_count: int,
    code: str = TRIVIAL_CODE,
    logicals: Sequence[dict[int, str]] = ({0: "X"}, {0: "Y"}, {0: "Z"}),
    stabilizers: Sequence[dict[int, str]] = (),
) -> bool | None:
    """Whether the gadget implements the ACTION, on which the compiler and the state vector have to agree.

    ``None`` if the compiler does not support the gadget even without an ACTION.
    """
    body = "\n".join(map(text, gates))
    source = f"{body}\nOUTPUT {port}"
    try:
        _, checks = compile_gadget(source, codes=code)
    except ValueError:
        return None
    frames = frames_of_state(gates, action, logicals, stabilizers, checks, qubit_count)
    wanted = "\n".join([*map(text, action), f"OUTPUT {port.split()[0]} 0"])
    try:
        found, _ = compile_gadget(source, wanted, code)
    except ValueError as error:
        assert not frames, (str(error), gates, action)
    else:
        assert found in frames, (found, frames, gates, action)
    return bool(frames)


def test_accepts_exactly_the_circuits_that_prepare_the_state() -> None:
    """Every ACTION against circuits that hide a magic state behind Clifford gates, and may damage it."""
    rng = random.Random(1)
    decisions = []
    for _ in range(60):
        clifford: list[Gate] = [
            rng.choice([("H", rng.randrange(3)), ("CX", *rng.sample(range(3), 2)), ("CZ", *rng.sample(range(3), 2))])
            for _ in range(rng.randint(0, 6))
        ]
        gates = [
            *rng.choice(STATES[:4]),
            *((rng.choice(["R", "RX"]), qubit) for qubit in (1, 2)),
            *clifford,
            *reversed(clifford),
            *rng.choice([[], [("M", 1), ("CX rec", -1, 0)], [("MPP", {1: "X", 2: "X"})], [("MPP", {0: "Z", 1: "X"})]]),
            *rng.choice([[], [], [("T", 0)], [("S", 0)], [("CZ", 0, 1)]]),
        ]
        decisions += [decide(gates, action, "Trivial 0", 3) for action in STATES]
    assert decisions.count(True) > 50 and decisions.count(False) > 50


# A magic state in the Steane code -------------------------------------------------------------------------------------

FACES = [(0, 1, 2, 3), (1, 2, 4, 5), (2, 3, 5, 6)]
STABILIZERS = [{qubit: basis for qubit in face} for basis in "XZ" for face in FACES]
SUPPORTS = {"transversal": range(7), "short": (0, 1, 4)}
"""Logical operators. The short ones commute with an error on another qubit, so that only the stabilizers show it."""


def steane_code(support: Iterable[int]) -> str:
    product = lambda factors: "*".join(f"{basis}{qubit}" for qubit, basis in factors.items())  # noqa: E731
    logicals = [product({qubit: basis for qubit in support}) for basis in "XZ"]
    return f"CODE Steane [[7,1,3]] {{ LOGICAL {' '.join(logicals)} STABILIZER {' '.join(map(product, STABILIZERS))} }}\n"


STEANE_PORT = "Steane 0 1 2 3 4 5 6"
INJECTION: Gate = ("TPP", {0: "Z", 1: "Z", 4: "Z"})
CULTIVATION: list[Gate] = [
    *(("RX", qubit) for qubit in range(7)),
    *(("MPP", {qubit: "Z" for qubit in face}) for face in FACES),
    *(("CX rec", offset, qubit) for offset, qubit in ((-3, 0), (-2, 4), (-1, 6))),  # Each of them is in one face only.
    INJECTION,
    *(("T", qubit) for qubit in range(7)),
    ("MPP", {qubit: "X" for qubit in range(7)}),  # With the rotations around it, this measures (X + Y)/sqrt(2).
    *(("T_DAG", qubit) for qubit in range(7)),
]
"""As in magic-state cultivation, 15 rotations make one logical T. This holds only at their exact angle."""


def decide_steane(gates: list[Gate], support: str, action: list[Gate] = STATES[0]) -> bool | None:
    logicals = [{qubit: basis for qubit in SUPPORTS[support]} for basis in "XYZ"]
    return decide(gates, action, STEANE_PORT, 7, steane_code(SUPPORTS[support]), logicals, STABILIZERS)


@pytest.mark.parametrize("support", SUPPORTS)
def test_accepts_a_transversal_check_only_with_its_actual_state(support: str) -> None:
    accepted = [decide_steane(CULTIVATION, support, action) for action in STATES]
    assert accepted == [True, True, True, *[False] * (len(STATES) - 3)]  # T_DAG and S T differ from T by a Pauli.


@pytest.mark.parametrize("support", SUPPORTS)
def test_decides_correctly_on_damaged_circuits(support: str) -> None:
    """A gate is missing, inverted, or followed by a wrong one. Some of these do no harm to the logical state.

    For example, without ``T 2`` the outcome of the transversal check is random and tells whether Z2 hits the state.
    """
    decisions = []
    for index, gate in enumerate(CULTIVATION):
        name, target = gate[0], gate[-1]
        if name == "RX":
            continue
        changes = [
            [gate, extra]
            for extra in (("H", 0), ("S", 5), ("T", 2), ("CX", 0, 6), ("CZ", 1, 4), ("CX", 3, 2), ("MPP", {2: "Z"}))
        ]
        if index not in (7, 8, 9):  # The corrections need these outcomes.
            changes.append([])
        if name[0] == "T":
            changes += [[(name.removesuffix("_DAG") if name.endswith("_DAG") else f"{name}_DAG", target)], [gate, gate]]
        for gates in changes:
            decisions.append(decide_steane([*CULTIVATION[:index], *gates, *CULTIVATION[index + 1 :]], support))
    assert decisions.count(True) > 2 and decisions.count(None) > 50


# Readouts and everything else -----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("measured", "action", "message"),
    [
        ("R 1 M 1 READOUT M0", "R 1 M 1", None),
        ("R 1 M 1 READOUT M0 FLIP", "R 1 X 1 M 1", None),
        ("RX 1 M 1 READOUT M0", "RX 1 M 1", None),
        ("RX 1 M 1 READOUT M0 FLIP", "RX 1 M 1", None),
        ("RX 1 M 1 M 1 READOUT M0 READOUT M1 FLIP", "RX 1 M 1 X 1 M 1", None),
        ("RX 1 T 1 1 1 1 MX 1 READOUT M0", "RX 1 Z 1 MX 1", None),
        ("R 1 M 1 READOUT M0 FLIP", "R 1 M 1", "the parity of READOUT #0 is 1, but it is 0 in the ACTION"),
        ("RX 1 T 1 1 1 1 MX 1 READOUT M0", "RX 1 MX 1", "READOUT #0 is 1, but it is 0 in"),
        ("R 1 M 1 READOUT M0", "RX 1 M 1", "READOUT #0 is 0, but it is random in"),
        ("RX 1 M 1 READOUT M0", "R 1 M 1", "READOUT #0 is random, but it is 0 in"),
        ("RX 1 M 1 M 1 READOUT M0 READOUT M1", "RX 1 M 1 RX 1 M 1", "READOUT #0 #1 is 0, but it is random in"),
        ("RX 1 2 M 1 2 READOUT M0 READOUT M1", "RX 1 M 1 X 1 M 1", "READOUT #0 #1 is random, but it is 1 in"),
        ("R 1 M 1 READOUT M0", "RX 1 T 1 MX 1", "READOUT #0 is random without noise"),
        ("R 1 M 1", "R 1 M 1", "the ACTION has 1 measurements, but the gadget has 0 readouts"),
    ],
)
def test_readouts_have_to_follow_the_distribution_of_the_action(measured: str, action: str, message: str | None) -> None:
    for gadget, ideal in ((measured, action), (f"{measured} {MAGIC}", f"{action} {MAGIC}")):
        if " T " not in gadget:
            continue
        if message is None:
            assert compile_gadget(gadget, ideal) == (set(), [])
        else:
            with pytest.raises(ValueError, match=f"GADGET 'G' ACTION: .*{message}"):
                compile_gadget(gadget, ideal)


@pytest.mark.parametrize(
    ("body", "action", "message"),
    [
        (MAGIC, "H 0 T 0 OUTPUT Trivial 0", "qubit 0 of the ACTION is used before it is reset"),
        ("H 0 T 0 OUTPUT Trivial 0", MAGIC, "qubit 0 of the gadget is used before it is reset"),
        (f"M 1 {MAGIC}", MAGIC, "qubit 1 of the gadget is used before it is reset"),
        (MAGIC, "RX 0 R 1 CX 0 1 OUTPUT Trivial 0", "needs the OUTPUT port to hold a noiseless logical Pauli times"),
        (MAGIC, "RX 0 R_Z(0.1) 0 OUTPUT Trivial 0", "@CLIFFORD_PROXY supports only non-Clifford gates that rotate by pi/4 or -pi/4"),
        (f"{MAGIC} VIRTUAL LZ0", MAGIC, "cannot be combined with VIRTUAL"),
        (f"R 1 M 1 READOUT AUTO {MAGIC}", f"R 1 M 1 {MAGIC}", "PRESELECT and READOUT AUTO are not supported with"),
        (f"R 1 M 1 PRESELECT rec[-1] {MAGIC}", MAGIC, "PRESELECT and READOUT AUTO are not supported with"),
    ],
)
def test_what_cannot_be_verified_is_rejected(body: str, action: str, message: str) -> None:
    with pytest.raises(ValueError) as error:
        compile_gadget(body, action)
    assert str(error.value).startswith("GADGET 'G' ACTION: ") and message in str(error.value)


def test_noise_and_annotations_need_no_reset() -> None:
    body = f"QUBIT_COORDS(0, 1) 0 1 X_ERROR(0.1) 0 1 TICK {MAGIC}"
    assert compile_gadget(body, MAGIC) == (set(), [])


@pytest.mark.parametrize(
    ("simulated", "message"),
    [
        ("T 0", None),
        ("H 0", "needs the OUTPUT port to hold"),
        ("T 0 @SIMULATE_ONLY H 1", "qubit 1 of the gadget is used before it is reset"),
        ("T_DAG 0", "the simulated and the decoded view have different Pauli frames"),
    ],
)
def test_the_simulated_view_is_verified_too(simulated: str, message: str | None) -> None:
    body = f"RX 0 @DECODE_ONLY T 0 @SIMULATE_ONLY {simulated} OUTPUT Trivial 0"
    if message is None:
        assert compile_gadget(body, MAGIC) == (set(), [])
    else:
        with pytest.raises(ValueError, match=message):
            compile_gadget(body, MAGIC)


def test_the_simulated_view_has_the_same_stabilizers() -> None:
    code = "CODE Pair [[2,1,1]] { LOGICAL X0*X1 Z0 STABILIZER Z0*Z1 }"
    body = "RX 0 R 1 CX 0 1 T 0 @SIMULATE_ONLY %s 1 OUTPUT Pair 0 1"
    assert compile_gadget(body % "I", "RX 0 T 0 OUTPUT Pair 0", code) == (set(), [([], False)])
    with pytest.raises(ValueError, match="the simulated and the decoded view have different stabilizers of the output"):
        compile_gadget(body % "X", "RX 0 T 0 OUTPUT Pair 0", code)


def test_a_declared_frame_has_to_be_the_one_of_the_gadget() -> None:
    """``T_DAG`` prepares the state of ``T`` times X."""
    gadget = MAGIC.replace("T 0 O", "T_DAG 0 O")
    declared = "PROPAGATE LZ0 FROM PROPAGATE LX0 FROM FLIP"
    assert compile_gadget(f"{gadget} {declared}", MAGIC) == compile_gadget(gadget, MAGIC) == ({1}, [])
    for wrong in ("PROPAGATE LZ0 FROM FLIP", "PROPAGATE LX0 FROM", "PROPAGATE LY0 FROM FLIP"):
        with pytest.raises(ValueError, match=f"another Pauli frame relative to the ACTION; fixed rows: {wrong}"):
            compile_gadget(f"{gadget} {wrong}", MAGIC)
    with pytest.raises(ValueError, match="needs PROPAGATE rows without terms; fixed rows: PROPAGATE LZ0 FROM M0"):
        compile_gadget(f"R 1 M 1 {gadget} PROPAGATE LZ0 FROM M0", MAGIC)


@pytest.mark.parametrize(("gates", "frame"), [("T", {1}), ("T_DAG", set()), ("S 0 T", {0}), ("Z 0 T", {0, 1})])
def test_the_compiled_frame_is_relative_to_the_action(gates: str, frame: set[int]) -> None:
    gadget = MAGIC.replace("T 0 O", "T_DAG 0 O")
    assert compile_gadget(gadget, f"RX 0 {gates} 0 OUTPUT Trivial 0") == (frame, [])
