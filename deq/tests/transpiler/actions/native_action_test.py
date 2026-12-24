"""ACTIONs of gadgets with ``@CLIFFORD_PROXY`` rotations, checked against an independent state-vector simulation."""

import itertools
import random
import re
from collections.abc import Iterable, Sequence

import numpy as np
import pytest
from deqagram import CodeDefinition, GadgetDefinition
from paulimer import SparsePauli

import deq.proto.deq_bin_pb2 as pb
from deq.circuit.parser import parse
from deq.proto import util_pb2
from deq.transpiler.actions.rotations import NativeCircuit, verify_native_action
from deq.transpiler.circuits.lowering import flatten_body
from deq.transpiler.jit_library_builder import build_jit_library

TRIVIAL_CODE = "CODE Trivial [[1,1,1]] { LOGICAL X0 Z0 }\n"
MAGIC = "RX 0 T 0 OUTPUT Trivial 0"
PAULIS = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1, -1])}

Gate = tuple
"""``(name, *qubits)``, ``("CX rec", offset, qubit)``, or a Pauli product as in ``("TPP", {0: "X", 1: "Z"})``."""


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
    qubit_count: int,
) -> list[set[int]]:
    """All frames in which every single outcome leaves the logical qubit in the pure state of a one-qubit ACTION.

    ``logicals`` are X, Y and Z of the logical qubit. All ``stabilizers`` have to be +1.
    """
    [(_, ideal)] = branches(action, 1)
    wanted = np.array([expectation({0: basis}, ideal) for basis in "XYZ"])
    y_sign = -1 if len(logicals[1]) % 4 == 3 else 1  # i X^n Z^n = -Y^n for n = 3 modulo 4.
    states = [state / np.linalg.norm(state) for _, state in branches(gates, qubit_count)]
    if not all(np.isclose(expectation(factors, state), 1) for factors in stabilizers for state in states):
        return []
    found = [np.array([expectation(factors, state) for factors in logicals]) * (1, y_sign, 1) for state in states]
    signs = {(): (1, 1, 1), (0,): (-1, -1, 1), (1,): (1, -1, -1), (0, 1): (-1, 1, -1)}
    return [set(frame) for frame, sign in signs.items() if all(np.allclose(wanted * sign, vector) for vector in found)]


# Expectation values ---------------------------------------------------------------------------------------------------


def random_gates(rng: random.Random, qubit_count: int, count: int) -> list[Gate]:
    def qubit() -> int:
        return rng.randrange(qubit_count)

    def product() -> dict[int, str]:
        return {q: rng.choice("XYZ") for q in sorted(rng.sample(range(qubit_count), rng.randint(1, qubit_count)))}

    gates: list[Gate] = [(rng.choice(["R", "RX"]), q) for q in range(qubit_count)]
    measured = 0
    for _ in range(count):
        choices: list[Gate] = [
            (rng.choice(["T", "T_DAG"]), qubit()),
            (rng.choice(["T", "T_DAG"]), qubit()),
            (rng.choice(["TPP", "TPP_DAG"]), product()),
            (rng.choice(["H", "S", "S_DAG"]), qubit()),
            (rng.choice(["CX", "CZ"]), *rng.sample(range(qubit_count), 2)),
            (rng.choice(["R", "RX"]), qubit()),
        ]
        if measured:
            choices.append((rng.choice(["CX rec", "CZ rec"]), -rng.randint(1, measured), qubit()))
        if measured < 3:
            choices.append(rng.choice([("M", qubit()), ("MX", qubit()), ("MPP", product())]))
        gates.append(rng.choice(choices))
        measured += gates[-1][0] in ("M", "MX", "MPP")
    return gates


@pytest.mark.parametrize("seed", range(40))
def test_expectation_values_are_those_of_the_state_vector(seed: int) -> None:
    """Every Pauli with every parity of outcomes, in circuits whose rotations mostly do not commute."""
    rng = random.Random(seed)
    qubit_count = rng.randint(2, 4)
    gates = random_gates(rng, qubit_count, rng.randint(5, 25))
    [source] = parse("GADGET G { " + "\n".join(map(text, gates)) + " }").definitions
    circuit = NativeCircuit.simulate(flatten_body(source.body), range(qubit_count))
    states = branches(gates, qubit_count)
    assert sum(np.vdot(state, state).real for _, state in states) == pytest.approx(1)
    for characters in itertools.product("IXYZ", repeat=qubit_count):
        factors = {qubit: basis for qubit, basis in enumerate(characters) if basis != "I"}
        values = [(records, expectation(factors, state)) for records, state in states]
        for selected in itertools.product((0, 1), repeat=len(circuit.records)):
            chosen = [index for index, is_chosen in enumerate(selected) if is_chosen]
            rational, root = circuit.expectation(SparsePauli(factors), chosen)
            wanted = sum((-1) ** sum(records[index] for index in chosen) * value for records, value in values)
            assert float(rational) + float(root) * 2**0.5 == pytest.approx(wanted, abs=1e-9), (factors, chosen)


# Decisions ------------------------------------------------------------------------------------------------------------


def frame_of(
    body: str, action: str, codes: str = TRIVIAL_CODE, readouts: tuple[list[int], ...] = (), flips: tuple[int, ...] = ()
) -> set[int]:
    """Verify an ACTION without the other analyses of the compiler, so that nothing else can reject the gadget.

    All stabilizers of the output have to be +1.
    """
    definitions = parse(f"{codes} GADGET G {{ {body} }} ACTION {{ {action} }}").definitions
    return verify_native_action(
        next(item for item in definitions if isinstance(item, GadgetDefinition)),
        {item.name: item for item in definitions if isinstance(item, CodeDefinition)},
        [pb.GadgetType.Readout(measurement_indices=measurements) for measurements in readouts],
        util_pb2.BitMatrix(rows=len(readouts), cols=1, i=flips, j=[0] * len(flips)),
        [([], False)] * (6 if "OUTPUT Steane" in body else 0),
    )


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
) -> bool:
    """Whether the gadget implements the ACTION, on which the verification and the state vector have to agree."""
    frames = frames_of_state(gates, action, logicals, stabilizers, qubit_count)
    lines = "\n".join(map(text, gates)), "\n".join(map(text, action))
    try:
        found = frame_of(f"{lines[0]}\nOUTPUT {port}", f"{lines[1]}\nOUTPUT {port.split()[0]} 0", code)
    except ValueError as error:
        assert not frames, (str(error), gates, action)
    else:
        assert found in frames, (found, frames, gates, action)
    return bool(frames)


def test_accepts_exactly_the_circuits_that_prepare_the_state() -> None:
    """Every ACTION against circuits that hide one of the states behind Clifford gates, and may damage it."""
    rng = random.Random(1)
    accepted = []
    for _ in range(60):
        clifford: list[Gate] = [
            rng.choice([("H", rng.randrange(3)), ("CX", *rng.sample(range(3), 2)), ("CZ", *rng.sample(range(3), 2))])
            for _ in range(rng.randint(0, 6))
        ]
        gates = [
            *rng.choice(STATES),
            *((rng.choice(["R", "RX"]), qubit) for qubit in (1, 2)),
            *clifford,
            *reversed(clifford),
            *rng.choice([[], [("M", 1), ("CX rec", -1, 0)], [("MPP", {1: "X", 2: "X"})], [("MPP", {0: "Z", 1: "X"})]]),
            *rng.choice([[], [], [("T", 0)], [("S", 0)], [("CZ", 0, 1)]]),
        ]
        accepted += [
            decide(gates, action, "Trivial 0", 3) for action in STATES
        ]
    assert 50 < sum(accepted) < len(accepted) - 50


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


def decide_steane(gates: list[Gate], support: str, action: list[Gate] = STATES[0]) -> bool:
    logicals = [{qubit: basis for qubit in SUPPORTS[support]} for basis in "XYZ"]
    return decide(gates, action, STEANE_PORT, 7, steane_code(SUPPORTS[support]), logicals, STABILIZERS)


def with_replacement(index: int, *gates: Gate) -> list[Gate]:
    return [*CULTIVATION[:index], *gates, *CULTIVATION[index + 1 :]]


@pytest.mark.parametrize("support", SUPPORTS)
def test_accepts_a_transversal_check_only_with_its_actual_state(support: str) -> None:
    accepted = [decide_steane(CULTIVATION, support, action) for action in STATES]
    assert accepted == [True, True, True, *[False] * (len(STATES) - 3)]  # T_DAG and S T differ from T by a Pauli.


@pytest.mark.parametrize("support", SUPPORTS)
@pytest.mark.parametrize("change", ["missing", "inverted", "twice"])
def test_rejects_every_circuit_with_one_wrong_rotation(change: str, support: str) -> None:
    for index, gate in enumerate(CULTIVATION):
        if gate[0][0] == "T":
            name, target = gate
            inverse = name.removesuffix("_DAG") if name.endswith("_DAG") else f"{name}_DAG"
            gates = {"missing": [], "inverted": [(inverse, target)], "twice": [gate, gate]}[change]
            assert not decide_steane(with_replacement(index, *gates), support), (index, change)


@pytest.mark.parametrize("support", SUPPORTS)
def test_decides_correctly_on_other_damaged_circuits(support: str) -> None:
    """A gate is missing or followed by a wrong one. Some of these do no harm to the logical state."""
    accepted = []
    for index, gate in enumerate(CULTIVATION):
        if gate[0] != "RX":
            if index not in (7, 8, 9):  # The corrections need these outcomes.
                accepted.append(decide_steane(with_replacement(index), support))
            for extra in (("H", 0), ("S", 5), ("T", 2), ("CX", 0, 6), ("CZ", 1, 4), ("CX", 3, 2), ("MPP", {2: "Z"})):
                accepted.append(decide_steane(with_replacement(index, gate, extra), support))
    assert 0 < sum(accepted) < len(accepted) - 50


def test_the_state_is_the_one_of_the_declared_code() -> None:
    body = "\n".join(map(text, CULTIVATION)) + f" OUTPUT {STEANE_PORT}"
    exchanged = re.sub(r"LOGICAL (\S+) (\S+)", r"LOGICAL \2 \1", steane_code(range(7)))
    with pytest.raises(ValueError, match=r"the gadget has <LX0> = 0, but the ACTION has <LX0> = 0.7071"):
        frame_of(body, "RX 0 T 0 OUTPUT Steane 0", exchanged)


# Measurements ---------------------------------------------------------------------------------------------------------

TELEPORT = "RX 0 T 0 R 1 CX 0 1 MX 0 OUTPUT Trivial 1"
CORRECTED = "RX 0 T 0 R 1 CX 0 1 MX 0 CZ rec[-1] 1 OUTPUT Trivial 1"
WITH_BYPRODUCT = "RX 0 T 0 RX 1 M 1 CZ rec[-1] 0 OUTPUT Trivial 0"
WITH_COIN = "RX 0 T 0 RX 1 M 1 OUTPUT Trivial 0"


def test_readouts_have_to_be_correlated_with_the_output_as_declared() -> None:
    assert frame_of(TELEPORT, WITH_BYPRODUCT, readouts=([0],)) == set()
    assert frame_of(CORRECTED, WITH_COIN, readouts=([0],)) == set()
    for body, action in (
        (TELEPORT, WITH_COIN),
        (CORRECTED, WITH_BYPRODUCT),
        (TELEPORT, WITH_BYPRODUCT.replace("CZ rec", "CX rec")),
        (TELEPORT.replace("T 0", "S 0"), WITH_BYPRODUCT),
        (TELEPORT, WITH_BYPRODUCT.replace("RX 1", "R 1")),
    ):
        with pytest.raises(ValueError, match="the gadget has"):
            frame_of(body, action, readouts=([0],))


def test_a_flipped_readout_changes_the_frame_or_the_decision() -> None:
    assert frame_of(TELEPORT, WITH_BYPRODUCT, readouts=([0],), flips=(0,)) == {0}
    body, action = "R 0 T 0 M 0 RX 1 T 1 OUTPUT Trivial 1", "RX 0 T 0 R 1 M 1 OUTPUT Trivial 0"
    assert frame_of(body, action, readouts=([0],)) == set()
    with pytest.raises(ValueError, match="more than a Pauli frame"):
        frame_of(body, action, readouts=([0],), flips=(0,))


def test_a_byproduct_that_no_readout_reports_is_rejected() -> None:
    with pytest.raises(ValueError, match="the gadget has <LX0> = 0, but the ACTION has <LX0> = 0.7071"):
        frame_of(TELEPORT, MAGIC)
    assert frame_of(CORRECTED, MAGIC) == set()


@pytest.mark.parametrize(
    ("body", "action", "message"),
    [
        (MAGIC, "T 0 OUTPUT Trivial 0", "qubit 0 is used before it is reset"),
        (MAGIC, "RX 1 T 1 OUTPUT Trivial 0", "qubit 0 is used before it is reset"),
        ("H 0 T 0 OUTPUT Trivial 0", MAGIC, "qubit 0 is used before it is reset"),
        (MAGIC, "RX 0 R 1 CX 0 1 OUTPUT Trivial 0", "has to be a pure state"),
        (MAGIC, "RX 0 T 0 M 0 OUTPUT Trivial 0", "1 measurements, but the gadget has 0 readouts"),
        (MAGIC, "RX 0 R_Z(0.1) 0 OUTPUT Trivial 0", "is not a rotation by pi/4"),
        (f"{MAGIC} VIRTUAL LZ0", MAGIC, "cannot be combined with VIRTUAL"),
        ("RX 0 T 0 R 1 M 1 PRESELECT rec[-1] OUTPUT Trivial 0", MAGIC, "is not supported"),
    ],
)
def test_what_cannot_be_verified_is_rejected(body: str, action: str, message: str) -> None:
    with pytest.raises(ValueError) as error:
        frame_of(body, action)
    assert message in str(error.value)


def test_the_simulated_view_is_verified_too() -> None:
    body = "RX 0 @DECODE_ONLY T 0 @SIMULATE_ONLY {} 0 OUTPUT Trivial 0"
    assert frame_of(body.format("T"), MAGIC) == set()
    with pytest.raises(ValueError, match="the gadget has <LX0>"):
        frame_of(body.format("H"), MAGIC)
    with pytest.raises(ValueError, match="more than a Pauli frame"):  # Each view has a frame, but not the same one.
        frame_of(body.format("T_DAG"), MAGIC)


# Compiler -------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("gates", "frame"), [("T", {1}), ("T_DAG", set()), ("S 0 T", {0}), ("Z 0 T", {0, 1})])
def test_the_compiled_frame_is_relative_to_the_action(gates: str, frame: set[int]) -> None:
    gadget = "GADGET G { RX 0 @CLIFFORD_PROXY T_DAG 0 OUTPUT Trivial 0 }"
    library = build_jit_library(parse(f"{TRIVIAL_CODE} {gadget} ACTION {{ RX 0 {gates} 0 OUTPUT Trivial 0 }}"))
    assert set(library.gadget_types[0].base.correction_propagation.i) == frame


def test_the_compiler_verifies_an_encoded_gadget() -> None:
    body = "\n".join(("@CLIFFORD_PROXY " if gate[0][0] == "T" else "") + text(gate) for gate in CULTIVATION)
    gadget = f"{steane_code((0, 1, 4))} GADGET G {{ {body} OUTPUT {STEANE_PORT} }}"
    # Without an ACTION, the frame comes from the analysis that the sampler uses.
    assert build_jit_library(parse(f"{gadget} ACTION {{ RX 0 T 0 OUTPUT Steane 0 }}")) == build_jit_library(parse(gadget))
    with pytest.raises(ValueError, match="GADGET 'G' ACTION: the gadget has <LX0> = -?0.7071, but the ACTION has <LX0> = 0"):
        build_jit_library(parse(f"{gadget} ACTION {{ RX 0 S 0 OUTPUT Steane 0 }}"))
