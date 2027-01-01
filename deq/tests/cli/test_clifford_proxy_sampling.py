"""Sampled outcomes of ``@CLIFFORD_PROXY`` gadgets against dense simulation of the native gates."""

import cmath
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest
import stim

deq_runtime = pytest.importorskip("deq_runtime")

from deqagram import GadgetDefinition, Instruction
from deq.circuit.parser import parse
from deq.cli.jit import jit_compile_program_to_file
from deq.transpiler.circuits.lowering import flatten_body
from deq.transpiler.jit_library_builder import build_jit_library

COPIES = 128
SHOTS = 8
TRIALS = COPIES * SHOTS
ATTEMPTS = 100_000

Bits = tuple[int, ...]


# ---------------------------------------------------------------------------
# Exact reference: branch over every measurement outcome of a dense state
# ---------------------------------------------------------------------------


def apply_pauli(state: np.ndarray, pauli: stim.PauliString) -> np.ndarray:
    x_bits, z_bits = (sum(1 << int(qubit) for qubit in np.flatnonzero(bits)) for bits in pauli.to_numpy())
    basis = np.arange(len(state))
    signs = 1 - 2.0 * (np.bitwise_count(basis & z_bits) % 2)
    y_phase = 1j ** (x_bits & z_bits).bit_count()
    result = np.empty_like(state)
    result[basis ^ x_bits] = pauli.sign * y_phase * signs * state
    return result


def apply_clifford(state: np.ndarray, name: str, qubits: list[int]) -> np.ndarray:
    matrix = stim.gate_data(name).unitary_matrix
    axes = [state.size.bit_length() - 2 - qubit for qubit in reversed(qubits)]
    tensor = np.moveaxis(state.reshape((2,) * (state.size.bit_length() - 1)), axes, range(len(qubits)))
    shape = tensor.shape
    tensor = (matrix @ tensor.reshape(len(matrix), -1)).reshape(shape)
    return np.moveaxis(tensor, range(len(qubits)), axes).reshape(-1)


def pauli_products(instruction: Instruction, num_qubits: int) -> list[stim.PauliString]:
    name = instruction.name.upper()
    if name in ("MPP", "TPP", "TPP_DAG", "R_PAULI"):
        products = " ".join(["MPP", *map(str, instruction.targets)])
        groups = stim.CircuitInstruction(products).target_groups()
        result = []
        for group in groups:
            product = stim.PauliString(num_qubits)
            for target in group:
                product[target.value] = target.pauli_type
                if target.is_inverted_result_target:
                    product.sign *= -1
            result.append(product)
        return result
    basis = name[2] if name.startswith("R_") else "X" if name in ("MX", "RX") else "Z"
    size = len(name) - 2 if name.startswith("R_") else 1
    targets = [str(target) for target in instruction.targets]
    result = []
    for start in range(0, len(targets), size):
        product = stim.PauliString(num_qubits)
        for target in targets[start : start + size]:
            product[int(target.lstrip("!"))] = basis
            product.sign *= -1 if target.startswith("!") else 1
        result.append(product)
    return result


def native_record_law(body: list[Instruction], num_qubits: int) -> dict[Bits, float]:
    """Exact joint law of the measurement records, for noise of probability one."""
    initial = np.zeros(1 << num_qubits, dtype=complex)
    initial[0] = 1
    branches: list[tuple[Bits, np.ndarray]] = [((), initial)]

    def project(observable: stim.PauliString) -> list[tuple[Bits, np.ndarray, int]]:
        projected = []
        for records, state in branches:
            image = apply_pauli(state, observable)
            for outcome in (0, 1):
                part = (state + (1 - 2 * outcome) * image) / 2
                if np.vdot(part, part).real > 1e-12:
                    projected.append((records, part, outcome))
        return projected

    for instruction in body:
        name = instruction.name.upper()
        if name in ("M", "MX", "MPP"):
            for observable in pauli_products(instruction, num_qubits):
                is_flipped = instruction.arguments == [1]
                branches = [
                    ((*records, outcome ^ is_flipped), state) for records, state, outcome in project(observable)
                ]
        elif name in ("R", "RX"):
            for observable in pauli_products(instruction, num_qubits):
                correction = stim.PauliString(num_qubits)
                correction[observable.pauli_indices()[0]] = "Z" if name == "RX" else "X"
                branches = [
                    (records, apply_pauli(state, correction) if outcome else state)
                    for records, state, outcome in project(observable)
                ]
        elif name in ("T", "T_DAG", "TPP", "TPP_DAG") or name.startswith("R_"):
            half_turns = float(instruction.arguments[0]) if instruction.arguments else 0.25
            phase = cmath.exp((-1j if name.endswith("_DAG") else 1j) * cmath.pi * half_turns)
            for axis in pauli_products(instruction, num_qubits):
                branches = [
                    (records, (1 + phase) / 2 * state + (1 - phase) / 2 * apply_pauli(state, axis))
                    for records, state in branches
                ]
        elif name in ("X_ERROR", "Y_ERROR", "Z_ERROR"):
            assert instruction.arguments == [1]
            for target in instruction.targets:
                branches = [(records, apply_clifford(state, name[0], [target.index])) for records, state in branches]
        else:
            targets = [str(target) for target in instruction.targets]
            size = 2 if name in ("CX", "CZ") else 1
            for start in range(0, len(targets), size):
                group = targets[start : start + size]
                if group[0].startswith("rec["):
                    offset, gate, qubits = int(group[0][4:-1]), name[1], [int(group[1])]
                    branches = [
                        (records, apply_clifford(state, gate, qubits) if records[offset] else state)
                        for records, state in branches
                    ]
                else:
                    qubits = [int(qubit) for qubit in group]
                    branches = [(records, apply_clifford(state, name, qubits)) for records, state in branches]
    law: dict[Bits, float] = defaultdict(float)
    for records, state in branches:
        law[records] += np.vdot(state, state).real
    return dict(law)


# ---------------------------------------------------------------------------
# Comparison of the exact and sampled joint check flips
# ---------------------------------------------------------------------------


def sample_records(directory: Path, source: str, seed: int) -> np.ndarray:
    """Sample ``TRIALS`` independent copies of the gadgets in the program, one per row."""
    qfile = parse(source)
    jit_path = directory / "circuit.deq.jit"
    jit_compile_program_to_file(build_jit_library(qfile), qfile, str(jit_path), program="Main")
    output = directory / "samples.b8"
    summary = deq_runtime.sample_jit(jit_path, output, seed=seed, shots=SHOTS, threads=1)
    records = stim.read_shot_data_file(
        path=str(output), format="b8", num_measurements=summary["measurements_per_shot"]
    )
    return records.reshape(TRIALS, -1)


def instructions(source: str) -> list[Instruction]:
    """Every gadget's instructions in order; the gadgets must share qubit labels."""
    gadgets = [definition for definition in parse(source).definitions if isinstance(definition, GadgetDefinition)]
    return [
        statement
        for gadget in gadgets
        for statement in flatten_body(list(gadget.body))
        if isinstance(statement, Instruction)
    ]


def native_law(source: str, num_qubits: int, parities: list[tuple[list[int], bool]]) -> dict[Bits, float]:
    law: dict[Bits, float] = defaultdict(float)
    for records, probability in native_record_law(instructions(source), num_qubits).items():
        law[tuple((sum(records[m] for m in members) + flip) % 2 for members, flip in parities)] += probability
    return dict(law)


def sampled_counts(records: np.ndarray, parities: list[tuple[list[int], bool]]) -> Counter[Bits]:
    columns = [records[:, members].sum(axis=1) % 2 ^ flip for members, flip in parities]
    return Counter(tuple(map(int, row)) for row in np.stack(columns, axis=1))


def surviving_flips(
    directory: Path, gadget: str, seed: int, unfinished_count: int, reject_unfinished: bool = False
) -> Counter[Bits]:
    """Flips of the unfinished checks and of the logical X and Z, for the attempts that ``sample_survivors`` accepts."""
    survivors = deq_runtime.sample_survivors(
        directory / "circuit.deq.jit", gadget, attempts=ATTEMPTS, seed=seed, reject_unfinished=reject_unfinished
    )
    counts: Counter[Bits] = Counter()
    for _, residual, unfinished, count in survivors:
        checks = (int(check in unfinished) for check in range(unfinished_count))
        counts[(*checks, int(0 in residual), int(1 in residual))] += count
    return counts


def assert_same_law(counts: Counter[Bits], law: dict[Bits, float], trials: int = TRIALS) -> None:
    assert counts.keys() <= law.keys(), f"sampled impossible flips {counts.keys() - law.keys()}"
    for flips, probability in law.items():
        sigma = np.sqrt(max(probability * (1 - probability), 1e-9) / trials)
        rate = counts[flips] / trials
        assert abs(rate - probability) < 5 * sigma + 1e-9, (flips, rate, probability)


def finished_parities(source: str) -> list[tuple[list[int], bool]]:
    [gadget] = build_jit_library(parse(source)).gadget_types
    return [
        ([measurement.measurement_index for measurement in check.measurements], check.base.naturally_flipped)
        for check in gadget.finished_checks
    ]


@pytest.mark.parametrize(
    "gates",
    [
        ["RX 0", "T 0", "MX 0"],
        ["RX 0", "T 0", "T 0", "MY 0"],
        ["RX 0", "T 0", "MPP X0", "MX 0"],
        ["RX 0", "M 0", "T 0", "MX 0"],
    ],
    ids=[
        "one T", "two T, which make an S", "only the parity of two outcomes is a check",
        "an unbiased outcome that tells the axis",
    ],
)
def test_biased_records_outside_the_checks_are_rejected(gates: list[str]) -> None:
    with pytest.raises(ValueError, match="may bias the parity of m0, which is not a check"):
        finished_parities("\n".join(["@CLIFFORD_PROXY", "GADGET G {", *gates, "}"]))


@pytest.mark.parametrize(
    "gates",
    [
        ["RX 0", "T 0", "R 1", "CX 0 1", "MX 0", "CZ rec[-1] 1", "T_DAG 1", "MX 1"],
        ["RX 0 1", "MPP Z0*Z1", "CX rec[-1] 0", "TPP Z0*Z1", "X_ERROR(1) 0", "MPP X0*X1", "MX 0"],
        ["RX 0", "M 0", "T 0", "M 0"],
        ["RX 0", "M 0", "CX rec[-1] 0", "T 0", "MX 0"],
    ],
    ids=[
        "a byproduct that depends on a uniform outcome", "a fault", "a rotation that flips nothing",
        "a corrected outcome that tells the axis",
    ],
)
def test_records_follow_the_native_law(tmp_path: Path, gates: list[str]) -> None:
    source = "\n".join(["@CLIFFORD_PROXY", "GADGET G {", *gates, "}", f"PROGRAM Main {{ REPEAT {COPIES} {{ G }} }}"])
    law = native_record_law(instructions(source), 2)
    records = sample_records(tmp_path, source, 1)
    assert_same_law(sampled_counts(records, [([record], False) for record in range(records.shape[1])]), law)


ROTATIONS = {"T {0}": "T_DAG {0}", "TPP Z{0}*Z{1}": "TPP_DAG Z{0}*Z{1}", "TPP !Z{0}*Z{1}": "TPP_DAG !Z{0}*Z{1}"}
CLIFFORDS = {"S {0}": "S_DAG {0}", "CX {0} {1}": "CX {0} {1}", "CZ {0} {1}": "CZ {0} {1}", "X {0}": "X {0}"}


def random_mirror(rng: random.Random, num_qubits: int) -> list[str]:
    """Random gates with commuting rotations, then their inverses, with certain Pauli faults in between."""
    forward: list[str] = []
    backward: list[str] = []
    for _ in range(10):
        gates = ROTATIONS if rng.random() < 0.6 else CLIFFORDS
        gate, inverse = rng.choice(list(gates.items()))
        if rng.random() < 0.5:
            gate, inverse = inverse, gate
        qubits = rng.sample(range(num_qubits), 2)
        forward.append(gate.format(*qubits))
        backward.insert(0, inverse.format(*qubits))
    body = forward + backward
    for _ in range(rng.randint(1, 3)):
        body.insert(rng.randint(0, len(body)), f"{rng.choice('XYZ')}_ERROR(1) {rng.randrange(num_qubits)}")
    return body


def assert_checks_match(directory: Path, body: list[str], num_qubits: int, seed: int = 1) -> dict[Bits, float]:
    """Compare a closed gadget's sampled check flips with the native law, and return the law."""
    source = "\n".join(["@CLIFFORD_PROXY", "GADGET G {", *body, "}", f"PROGRAM Main {{ REPEAT {COPIES} {{ G }} }}"])
    parities = finished_parities(source)
    law = native_law(source, num_qubits, parities)
    assert_same_law(sampled_counts(sample_records(directory, source, seed), parities), law)
    session = deq_runtime.JitSamplerSession(directory / "circuit.deq.jit", seed=seed)
    applied = [session.apply("G").measurements for _ in range(TRIALS)]
    records = np.unpackbits(np.frombuffer(b"".join(applied), dtype=np.uint8), bitorder="little").reshape(TRIALS, -1)
    assert_same_law(sampled_counts(records, parities), law)
    unflipped = law.get((0,) * len(parities), 0.0)
    assert_same_law(surviving_flips(directory, "G", seed, 0), {(0, 0): unflipped}, ATTEMPTS)
    return law


@pytest.mark.parametrize("seed", range(20))
def test_random_faults_match_the_native_circuit(tmp_path: Path, seed: int) -> None:
    body = ["RX 0 1 2 3", *random_mirror(random.Random(seed), 4), "MX 0 1 2 3"]
    law = assert_checks_match(tmp_path, body, 4, seed)
    assert all(len(flips) == 4 for flips in law)


def test_records_of_random_gadgets_are_uniform_given_their_checks_or_rejected() -> None:
    """The sampler draws the records uniformly among those with the sampled checks. This has to hold for any faults."""
    rng = random.Random(1)
    accepted = rejected = 0
    for _ in range(300):
        prepare = rng.choice([["RX 0 1 2"], ["RX 0 1 2", "MPP Z0*Z1"], ["RX 0 1 2", "MPP Z0*Z1", "CX rec[-1] 0"]])
        gates = [gate for gate in random_mirror(rng, 3) if "ERROR" not in gate]
        gates.insert(rng.randint(0, len(gates)), rng.choice(["R 3", "MX 2", "MPP X2*X3", "MPP X0*X1"]))
        if rng.random() < 0.3:
            gates.pop(rng.randrange(len(gates)))
        measure = rng.choice(["MX 0 1 2", "MPP X0*X1 Z0*Z1", "MPP Y0 X0 X1*X2", "M 0 CX rec[-1] 1 MX 1 2"])
        body = [*prepare, *gates, measure]
        try:
            checks = finished_parities("\n".join(["@CLIFFORD_PROXY", "GADGET G {", *body, "}"]))
        except ValueError:
            rejected += 1
            continue
        accepted += 1
        for fault_count in range(4):
            faulty = list(body)
            for _ in range(fault_count):
                faulty.insert(rng.randint(1, len(faulty)), f"{rng.choice('XYZ')}_ERROR(1) {rng.randrange(3)}")
            groups: dict[Bits, list[float]] = defaultdict(list)
            law = native_record_law(instructions("\n".join(["@CLIFFORD_PROXY", "GADGET G {", *faulty, "}"])), 4)
            for records, probability in law.items():
                groups[tuple(sum(records[m] for m in members) % 2 for members, _ in checks)].append(probability)
            size = 2 ** (len(next(iter(law))) - len(checks))
            for group in groups.values():
                assert len(group) == size and np.allclose(group, group[0]), faulty
    assert accepted > 30 and rejected > 30


REPETITION = """
CODE Repetition [[3,1,1]] {
    STABILIZER Z0*Z1 Z1*Z2
    LOGICAL X0*X1*X2 Z0
}
"""


def magic_state_source(prepare: list[str], logical: str) -> str:
    """Prepare a repetition-encoded magic state, then measure its stabilizers and one logical Pauli."""
    return "\n".join([
        REPETITION,
        "@CLIFFORD_PROXY", "GADGET Prepare {", *prepare, "OUTPUT Repetition 0 1 2", "}",
        "GADGET Measure {",
        "INPUT Repetition 0 1 2",
        f"MPP Z0*Z1 Z1*Z2 {logical}",
        "READOUT rec[-1]",
        "}",
        f"PROGRAM Main {{ REPEAT {COPIES} {{ Prepare 0  Measure 0  ASSERT_EQ rec[-1] 0 }} }}",
    ])


def assert_magic_state_matches(directory: Path, prepare: list[str], num_qubits: int, seed: int = 1) -> None:
    """Compare the joint law of the checks and the logical frame with the native output state.

    The sampler reports whether the output's Pauli frame relative to ``T|+>`` flips the logical
    outcome, so an average of ``1 - 2 * flip`` rescales the expectation value of ``T|+>``.
    """
    for logical in ("X0*X1*X2", "Y0*X1*X2"):
        source = magic_state_source(prepare, logical)
        [gadget] = [g for g in build_jit_library(parse(source)).gadget_types if g.base.name == "Prepare"]
        count = len(gadget.base.measurements)

        def members(check) -> list[int]:
            return [measurement.measurement_index for measurement in check.measurements]

        parities = [(members(check), check.base.naturally_flipped) for check in gadget.finished_checks]
        for index, check in enumerate(gadget.unfinished_checks):
            parities.append(([*members(check), count + index], check.base.naturally_flipped))
        parities.append(([count + 2], False))

        noisy = native_law(source, num_qubits, parities)
        frames: dict[Bits, float] = {}
        for flips in {key[:-1] for key in noisy}:
            weight = [noisy.get((*flips, outcome), 0.0) for outcome in (0, 1)]
            flipped = (sum(weight) - (weight[0] - weight[1]) * np.sqrt(2)) / 2
            assert -1e-9 < flipped < sum(weight) + 1e-9
            frames[(*flips, 0)], frames[(*flips, 1)] = sum(weight) - flipped, flipped
        possible = {key: probability for key, probability in frames.items() if probability > 1e-9}
        assert_same_law(sampled_counts(sample_records(directory, source, seed), parities), possible)
        # Survivors are relative to the noiseless output, itself a fixed Pauli times ``T|+>``.
        constants = gadget.base.correction_propagation
        noiseless = {row for row, column in zip(constants.i, constants.j) if column == constants.cols - 1}
        finished_count = len(gadget.finished_checks)
        surviving = {key[finished_count:]: rate for key, rate in possible.items() if not any(key[:finished_count])}
        unflipped = {key: rate for key, rate in surviving.items() if not any(key[:-1])}
        for reject_unfinished, expected in ((False, surviving), (True, unflipped)):
            counts: Counter[Bits] = Counter()
            for (*unfinished, x, z), count in surviving_flips(directory, "Prepare", seed, 2, reject_unfinished).items():
                frame = [x ^ (0 in noiseless), z ^ (1 in noiseless)]
                counts[(*unfinished, frame[0] ^ (frame[1] if logical[0] == "Y" else 0))] += count
            assert_same_law(counts, expected, ATTEMPTS)


@pytest.mark.parametrize("seed", range(12))
def test_random_faults_match_the_native_magic_state(tmp_path: Path, seed: int) -> None:
    gate = ("T", "T_DAG")[seed % 2]
    prepare = ["RX 0", "R 1 2", f"{gate} 0", "CX 0 1 1 2", *random_mirror(random.Random(seed), 3)]
    assert_magic_state_matches(tmp_path, prepare, 3, seed)


@pytest.mark.parametrize("fault", ["", "X_ERROR(1) 0", "Z_ERROR(1) 0"])
@pytest.mark.parametrize("byproduct", ["", "X 0", "Z 0", "S 0", "S_DAG 0"])
@pytest.mark.parametrize("gate", ["T", "T_DAG"])
def test_magic_states_of_every_orientation(tmp_path: Path, gate: str, byproduct: str, fault: str) -> None:
    """``S**k P T|+>`` is a Pauli times ``T|+>``, although its proxy is an ``X`` or a ``Y`` eigenstate."""
    prepare = ["RX 0", "R 1 2", fault, f"{gate} 0", byproduct, "CX 0 1 1 2"]
    assert_magic_state_matches(tmp_path, prepare, 3)


CCZ = ["TPP Z0 Z1 Z2 Z0*Z1*Z2", "TPP_DAG Z0*Z1 Z1*Z2 Z0*Z2"]
CCZ_INVERSE = [gate.replace("TPP_DAG", "TPP ").replace("TPP Z0 Z1 Z2", "TPP_DAG Z0 Z1 Z2") for gate in CCZ]

CLOSED_GADGETS = {
    "repeated rotations are Paulis": ["RX 0", *["T 0"] * 4, "Z_ERROR(1) 0", "MX 0"],
    "a rotation of an eigenstate": ["R 0", "T 0", "X_ERROR(1) 0", "T 0", "M 0"],
    "an inverted measurement": [
        "RX 0", "T 0", "X_ERROR(1) 0", "T_DAG 0", "H 0", "M !0",
    ],
    "a fault reaching both rotations cancels": [
        "RX 0", "X_ERROR(1) 0", "T 0", "T_DAG 0", "MX 0",
    ],
    "two faults on one wire cancel": [
        "RX 0", "T 0", "X_ERROR(1) 0", "X_ERROR(1) 0", "T_DAG 0", "MX 0",
    ],
    "a product rotation": [
        "RX 0 1", "TPP Z0*Z1", "X_ERROR(1) 0", "TPP_DAG Z0*Z1", "MPP X0*X1", "MX 0",
    ],
    "an X rotation": ["R 0", "TPP X0", "Z_ERROR(1) 0", "TPP_DAG X0", "M 0"],
    "a Y rotation": ["R 0", "TPP Y0", "X_ERROR(1) 0", "TPP_DAG Y0", "M 0"],
    "commuting axes in three bases": [
        "R 0 1", "TPP X0*X1 Y0*Y1 Z0*Z1", "X_ERROR(1) 0", "Z_ERROR(1) 1",
        "TPP_DAG X0*X1 Y0*Y1 Z0*Z1", "M 0 1",
    ],
    "CCZ as seven rotations": ["RX 0 1 2", *CCZ, "X_ERROR(1) 0", *CCZ_INVERSE, "MX 0 1 2"],
    "measurement-controlled feedback carries a fault": [
        "RX 0", "R 1", "X_ERROR(1) 1", "M 1", "T 0", "CX rec[-1] 0", "T_DAG 0", "MX 0",
    ],
    "a noisy measurement controls feedback": [
        "RX 0", "R 1", "M(1) 1", "T 0", "CX rec[-1] 0", "T_DAG 0", "MX 0",
    ],
    "a random outcome between rotations": [
        "RX 0", "T 0", "R 1", "CX 0 1", "MX 0", "CZ rec[-1] 1", "X_ERROR(1) 1",
        "T_DAG 1", "MX 1",
    ],
    "a reset ancilla": [
        "RX 0", "R 1", "T 0", "CX 0 1", "X_ERROR(1) 1", "T 1",
        "T_DAG 1", "CX 0 1", "R 1", "T_DAG 0", "MX 0", "M 1",
    ],
}


@pytest.mark.parametrize(
    ("rotation", "inverse", "fault"),
    [
        ("R_X(0.25) 0", "R_X(-0.25) 0", "Z_ERROR(1) 0"),
        ("R_Y(-0.25) 0", "TPP Y0", "Z_ERROR(1) 0"),
        ("R_Z(0.25) 0 1", "T_DAG 0 1", "X_ERROR(1) 0"),
        ("R_XX(0.25) 0 1", "TPP_DAG X0*X1", "Z_ERROR(1) 1"),
        ("R_YY(0.25) 0 1", "R_YY(-0.25) 0 1", "X_ERROR(1) 1"),
        ("R_ZZ(-0.25) 0 1", "TPP Z0*Z1", "X_ERROR(1) 0"),
        ("R_PAULI(0.25) !X0*Y1", "TPP_DAG !X0*Y1", "X_ERROR(1) 1"),
    ],
)
def test_equivalent_rotations_match_the_native_circuit(
    tmp_path: Path, rotation: str, inverse: str, fault: str
) -> None:
    body = [f"{rotation}", fault, f"{inverse}"]
    laws = [
        assert_checks_match(tmp_path, [f"{reset} 0 1", *body, f"{measure} 0 1"], 2)
        for reset, measure in (("R", "M"), ("RX", "MX"))
    ]
    assert max(map(len, laws)) == 2


@pytest.mark.parametrize("body", CLOSED_GADGETS.values(), ids=CLOSED_GADGETS)
def test_closed_gadgets_match_the_native_circuit(tmp_path: Path, body: list[str]) -> None:
    assert_checks_match(tmp_path, body, 3)
