"""Build and validate the shared lattice-surgery workload without running decoders."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import random
import re

import stim

from deqagram import (
    AssertStatement,
    CodeDefinition,
    ComposeDefinition,
    ConditionalCorrection,
    GadgetDefinition,
    Instruction,
    ProgramDefinition,
    QubitTarget,
)
from deq.circuit.parser import parse
from deq.cli.jit import compile_program_for_jit, export_program_stim
from deq.proto.deq_jit_pb2 import JitLibrary
from deq.transpiler.compose_builder import expand_compose_circuit
from deq.transpiler.jit_library_builder import build_jit_library
from deq.transpiler.jit_transpiler import flatten_body
from deq.transpiler.loss.model_none import NoLossModel
from deq.transpiler.program_timing import gadget_timing


@dataclass(frozen=True)
class Check:
    basis: str
    row: int
    column: int
    qubits: tuple[int, ...]


def patch_checks(
    data: dict[tuple[int, int], int], rows: int, columns: int
) -> list[Check]:
    checks = []
    for row in range(rows + 1):
        for column in range(columns + 1):
            if row == 0:
                basis = "Z" if 0 < column < columns and column % 2 == 0 else None
            elif row == rows:
                basis = "Z" if 0 < column < columns and column % 2 == 1 else None
            elif column == 0:
                basis = "X" if row % 2 == 1 else None
            elif column == columns:
                basis = "X" if row % 2 == 0 else None
            else:
                basis = "Z" if (row + column) % 2 == 0 else "X"
            if basis is not None:
                qubits = tuple(
                    data[coordinate]
                    for coordinate in (
                        (row - 1, column - 1),
                        (row - 1, column),
                        (row, column - 1),
                        (row, column),
                    )
                    if coordinate in data
                )
                checks.append(Check(basis, row, column, qubits))
    if len(checks) != rows * columns - 1:
        raise ValueError("incorrect rotated-patch stabilizer count")
    return checks


def targets(qubits: Iterable[int | str]) -> str:
    return " ".join(map(str, qubits))


def noise_line(channel: str, probability: float | None, qubits) -> list[str]:
    """Return a noise instruction, or nothing for an omitted channel (``None``)."""
    return [] if probability is None else [f"{channel}({probability}) {targets(qubits)}"]


def reset(qubits: list[int], basis: str, probability: float | None) -> list[str]:
    if not qubits:
        return []
    error = "Z_ERROR" if basis == "X" else "X_ERROR"
    return [f"R{basis} {targets(qubits)}", *noise_line(error, probability, qubits)]


def extraction_round(
    data: dict[tuple[int, int], int], checks: list[Check], probability: float | None,
    *, use_3aux: bool = False, measurement_probability: float | None = None,
) -> list[str]:
    """Return one syndrome round.

    ``probability`` applies to resets and gates (``None`` omits them);
    ``measurement_probability`` defaults to ``probability``.
    """
    if measurement_probability is None:
        measurement_probability = probability
    if use_3aux:
        return _extraction_round_3aux(
            data, checks, probability, measurement_probability=measurement_probability
        )[0]
    ancillas = list(range(max(data.values()) + 1, max(data.values()) + 1 + len(checks)))
    lines = []
    for basis in ("Z", "X"):
        lines.extend(
            reset(
                [
                    ancilla
                    for ancilla, check in zip(ancillas, checks)
                    if check.basis == basis
                ],
                basis,
                probability,
            )
        )
    lines.extend(noise_line("DEPOLARIZE1", probability, data.values()))
    offsets = {
        "Z": [(-1, -1), (-1, 0), (0, -1), (0, 0)],
        "X": [(-1, -1), (0, -1), (-1, 0), (0, 0)],
    }
    for layer in range(4):
        pairs: list[int] = []
        for ancilla, check in zip(ancillas, checks):
            delta_row, delta_column = offsets[check.basis][layer]
            coordinate = check.row + delta_row, check.column + delta_column
            if coordinate in data:
                qubit = data[coordinate]
                pairs.extend(
                    (qubit, ancilla) if check.basis == "Z" else (ancilla, qubit)
                )
        if len(set(pairs)) != len(pairs):
            raise ValueError("syndrome-extraction layer reuses a qubit")
        lines.append(f"CX {targets(pairs)}")
        lines.extend(noise_line("DEPOLARIZE2", probability, pairs))
        idle = sorted((set(data.values()) | set(ancillas)) - set(pairs))
        if idle:
            lines.extend(noise_line("DEPOLARIZE1", probability, idle))
        lines.append("TICK")
    for basis in ("Z", "X"):
        lines.append(
            f"M{basis}({measurement_probability}) {targets(ancilla for ancilla, check in zip(ancillas, checks) if check.basis == basis)}"
        )
    lines.extend(noise_line("DEPOLARIZE1", probability, data.values()))
    return lines


def _extraction_round_3aux(
    data: dict[tuple[int, int], int], checks: list[Check], probability: float | None,
    *, first_basis: str = "Z", measurement_probability: float | None = None,
) -> tuple[list[str], list[list[int]]]:
    """Return a standalone 3aux round and each check's measurement parity.

    Figures 2-4 and 8 of https://arxiv.org/abs/2310.12981v1, transposed
    to align hook errors with this patch's boundaries. Each round includes
    ramp-up/down; auxiliary qubits do not cross gadget ports.
    Only ``first_basis`` parities directly measure the input stabilizers;
    the other basis is measured after the first basis's Pauli byproducts.
    """
    offsets = {
        "Z": [(-1, -1), (0, 0), (-1, 0), (0, -1)],
        "X": [(0, -1), (-1, 0), (-1, -1), (0, 0)],
    }
    stages: list[list[tuple[str, tuple[int, ...], int | None]]] = [
        [] for _ in range(8)
    ]
    next_ancilla = max(data.values()) + 1
    for index, check in enumerate(checks):
        conjugate = "X" if check.basis == "Z" else "Z"
        qubits = [
            data.get((check.row + row, check.column + column))
            for row, column in offsets[check.basis]
        ]
        present = {position for position, qubit in enumerate(qubits) if qubit is not None}
        if present not in ({0, 1, 2, 3}, {0, 2}, {1, 3}):
            raise ValueError("3aux extraction requires bulk or aligned boundary checks")
        start = 0 if check.basis == first_basis else 2

        def measure(step: int, basis: str, *support: int) -> None:
            stages[start + step].append(
                (basis, support, index if basis == check.basis else None)
            )

        if len(present) == 2:
            ancilla = next_ancilla
            next_ancilla += 1
            first_step = 0 if 0 in present else 1
            measure(first_step, conjugate, ancilla)
            for position, qubit in enumerate(qubits):
                if qubit is not None:
                    measure(position + 1, check.basis, ancilla, qubit)
            measure(first_step + 4, conjugate, ancilla)
        else:
            auxiliary_a, auxiliary_b, auxiliary_c = range(next_ancilla, next_ancilla + 3)
            next_ancilla += 3
            measure(0, conjugate, auxiliary_a)
            measure(1, check.basis, auxiliary_b)
            measure(1, conjugate, auxiliary_c)
            measure(2, conjugate, auxiliary_a, auxiliary_b)
            measure(3, conjugate, auxiliary_b, auxiliary_c)
            measure(4, conjugate, auxiliary_a)
            measure(4, check.basis, auxiliary_b)
            measure(5, conjugate, auxiliary_c)
            for position, qubit in enumerate(qubits):
                if qubit is not None:
                    ancilla = auxiliary_a if position % 2 == 0 else auxiliary_c
                    measure(position + 1, check.basis, ancilla, qubit)

    ancillas = list(range(max(data.values()) + 1, next_ancilla))
    active = set(data.values()) | set(ancillas)
    # Initialize scratch qubits explicitly, independent of their incoming state.
    if measurement_probability is None:
        measurement_probability = probability
    lines = reset(ancillas, "Z", probability)
    syndromes: list[list[int]] = [[] for _ in checks]
    measurement = 0
    for stage in stages:
        used: set[int] = set()
        for basis, support, check_index in stage:
            if used.intersection(support):
                raise ValueError("3aux syndrome-extraction layer reuses a qubit")
            used.update(support)
            lines.append(
                f"M{basis * len(support)}({measurement_probability}) {targets(support)}"
            )
            lines.extend(noise_line(f"DEPOLARIZE{len(support)}", probability, support))
            if check_index is not None:
                syndromes[check_index].append(measurement)
            measurement += 1
        idle = sorted(active - used)
        if idle:
            lines.extend(noise_line("DEPOLARIZE1", probability, idle))
        lines.append("TICK")
    return lines, syndromes


def action_block(
    input_codes: list[str], body: list[str], output_codes: list[str]
) -> str:
    """Render a logical contract for the library's one-logical-qubit codes."""
    return "\n".join(
        ["ACTION {"]
        + [f"    INPUT {code} {index}" for index, code in enumerate(input_codes)]
        + [f"    {line}" for line in body]
        + [f"    OUTPUT {code} {index}" for index, code in enumerate(output_codes)]
        + ["}"]
    )


def gadget(
    name: str,
    inputs: list[list[int]],
    body: list[str],
    outputs: list[list[int]],
    action: list[str],
    *,
    input_code: str = "SurfaceCode",
    output_code: str = "SurfaceCode",
    syndrome_checks: bool = True,
) -> str:
    lines = [
        '@CHECKS("syndrome", metachecks=1)' if syndrome_checks else '@CHECKS("auto")',
        f"GADGET {name} {{",
    ]
    lines.extend(f"    INPUT {input_code} {targets(port)}" for port in inputs)
    lines.extend(f"    {line}" for line in body)
    lines.extend(f"    OUTPUT {output_code} {targets(port)}" for port in outputs)
    lines.append("}")
    return "\n".join(lines) + " " + action_block(
        [input_code] * len(inputs), action, [output_code] * len(outputs)
    )


def compose(
    name: str, body: list[str], inputs: int, outputs: int, action: list[str]
) -> str:
    return "\n".join(
        [f"COMPOSE {name} {{"]
        + [f"    INPUT SurfaceCode {port}" for port in range(inputs)]
        + [f"    {line}" for line in body]
        + [f"    OUTPUT SurfaceCode {port}" for port in range(outputs)]
        + ["}"]
    ) + " " + action_block(["SurfaceCode"] * inputs, action, ["SurfaceCode"] * outputs)


def seconds_to_ns(seconds: float) -> int:
    value = Decimal(str(seconds)) * 1_000_000_000
    if not value.is_finite() or value < 0 or value != value.to_integral_value():
        raise ValueError("seconds must be finite, nonnegative integer nanoseconds")
    return int(value)


def decimal_seconds(nanoseconds: int) -> str:
    seconds, fraction = divmod(nanoseconds, 1_000_000_000)
    return f"{seconds}.{fraction:09d}".rstrip("0").rstrip(".")


def block_duration_ns(distance: int, block_seconds: float | None) -> int:
    if distance < 3 or distance % 2 != 1:
        raise ValueError("distance must be odd and at least 3")
    duration = (
        distance * 10_000_000
        if block_seconds is None
        else seconds_to_ns(block_seconds)
    )
    if duration < distance:
        raise ValueError("each syndrome round needs at least one nanosecond")
    return duration


def start_annotation(start_ns: int, duration_ns: int = 0) -> str:
    return (
        f"@START(at={decimal_seconds(start_ns)},"
        f"duration={decimal_seconds(duration_ns)})"
    )


NOISE_MODELS = ("circuit", "measurement")
CIRCUITS = ("brickwall", "ladder", "random")
PROGRAM_NAMES = {"brickwall": "Brickwall", "ladder": "Ladder", "random": "Random"}


@dataclass(frozen=True)
class RandomLayers:
    """How ``random_program`` draws its layers.

    The layers repeat with a period of ``period`` layers, each drawn from its
    own random stream, so that ``generate_large_jit.py`` can extend a compiled
    template to any depth. ``pair_probability`` is the chance that a wire
    starts an MZZ or MXX merge with its right neighbour; an unpaired wire is
    measured and prepared again with ``reset_probability``, and otherwise idles
    for a block.
    """

    period: int = 1000
    pair_probability: float = 0.8
    reset_probability: float = 0.1


def surgery_library(
    distance: int, probability: float, block_seconds: float | None = None,
    *, use_3aux: bool = False, noise: str = "circuit", circuit: str = "brickwall",
    feedforward: bool = True,
) -> str:
    """Build the surgery library, optionally using pairwise 3aux extraction.

    ``noise="circuit"`` applies ``probability`` to resets, gates, idles, and
    measurements; ``noise="measurement"`` keeps only measurement flips.
    ``circuit="ladder"`` adds ``RX1_MZZ`` and ``MXX_MZ0``, which prepare and
    measure the CNOT ancilla inside the merges, and a two-block ``CNOT``;
    ``circuit="random"`` adds neither, and no ``CNOT``.

    ``feedforward=False`` (ladder and random only) drops the CNOT's classical
    feedforward, its ``CONDITIONAL`` Pauli corrections; the random circuit has
    no CNOT, and its merges' ACTIONs need no corrections. With them, each XX readout of a
    ladder layer waits for the next CNOT's XX readout, whose correction it
    reads, so one slow readout stalls every CNOT before it along the ladder.
    Every correction is a Pauli and the circuit is Clifford, so a client can
    instead track them as a Pauli frame and apply it to the readouts in
    post-processing; readouts then depend on no other readout. This works only
    because the corrections are Pauli: a non-Pauli correction, such as the S
    correction of a T gate by teleportation, changes later operations and must
    be applied in the middle of the circuit.
    """
    if not feedforward and circuit == "brickwall":
        raise ValueError("only the ladder and random circuits can drop their feedforward")
    if distance < 3 or distance % 2 != 1:
        raise ValueError("distance must be odd and at least 3")
    if not 0 <= probability < 0.5:
        raise ValueError("probability must be in [0, 0.5)")
    if noise not in NOISE_MODELS:
        raise ValueError(f"noise must be one of {NOISE_MODELS}")
    if circuit not in CIRCUITS:
        raise ValueError(f"circuit must be one of {CIRCUITS}")
    gate_probability = probability if noise == "circuit" else None
    count = distance**2
    first = list(range(count))
    second = list(range(count, 2 * count))
    data = {
        (row, column): row * distance + column
        for row in range(distance)
        for column in range(distance)
    }
    checks = patch_checks(data, distance, distance)
    logical_x = "*".join(f"X{column}" for column in range(distance))
    logical_z = "*".join(f"Z{row * distance}" for row in range(distance))
    stabilizers = " ".join(
        "*".join(f"{check.basis}{qubit}" for qubit in check.qubits) for check in checks
    )
    parts = [
        f"CODE SurfaceCode [[{count},1,{distance}]] {{\n"
        f"    LOGICAL {logical_x} {logical_z}\n    STABILIZER {stabilizers}\n}}"
    ]
    round_body = extraction_round(
        data, checks, gate_probability, use_3aux=use_3aux,
        measurement_probability=probability,
    )
    parts.append(
        gadget("SyndromeRound", [first], round_body, [first], [], syndrome_checks=not use_3aux)
    )
    parts.append(compose("Syndrome", ["SyndromeRound 0"] * distance, 1, 1, []))
    for basis in ("Z", "X"):
        logical = first[:distance] if basis == "Z" else first[::distance]
        for bit in (0, 1):
            body = reset(first, basis, gate_probability)
            if bit:
                body.append(f"{'X' if basis == 'Z' else 'Z'} {targets(logical)}")
                body.extend(noise_line("DEPOLARIZE1", gate_probability, logical))
            action = [f"R{basis} 0"]
            if bit:
                action.append(f"{'X' if basis == 'Z' else 'Z'} 0")
            name = f"Prepare{basis}{bit}"
            parts.append(
                gadget(
                    f"{name}Begin", [], body + round_body, [first], action,
                    syndrome_checks=not use_3aux,
                )
            )
            parts.append(
                compose(
                    name,
                    [f"{name}Begin 0"] + ["SyndromeRound 0"] * (distance - 1),
                    0,
                    1,
                    action,
                )
            )
        readout = first[::distance] if basis == "Z" else first[:distance]
        body = [
            f"M{basis}({probability}) {targets(first)}",
            f"READOUT {' '.join(f'rec[-{count - qubit}]' for qubit in readout)}",
        ]
        parts.append(
            gadget(f"Measure{basis}", [first], body, [], [f"M{basis} 0"], syndrome_checks=False)
        )

    parts.append(
        gadget(
            "PrepareXNonFT",
            [],
            reset(first, "X", gate_probability) + round_body,
            [first],
            ["RX 0"],
            syndrome_checks=not use_3aux,
        )
    )

    for basis in ("Z", "X"):
        rows, columns = (
            (distance, 2 * distance + 1)
            if basis == "Z"
            else (2 * distance + 1, distance)
        )
        merged = {}
        seam = []
        for row in range(rows):
            for column in range(columns):
                coordinate = column if basis == "Z" else row
                if coordinate < distance:
                    qubit = row * distance + column
                elif coordinate == distance:
                    qubit = 2 * count + (row if basis == "Z" else column)
                    seam.append(qubit)
                else:
                    qubit = count + (
                        row * distance + column - distance - 1
                        if basis == "Z"
                        else (row - distance - 1) * distance + column
                    )
                merged[row, column] = qubit
        merged_checks = patch_checks(merged, rows, columns)
        code_name = f"Merged{basis}{basis}"
        merged_x = "*".join(f"X{merged[0, column]}" for column in range(columns))
        merged_z = "*".join(f"Z{merged[row, 0]}" for row in range(rows))
        merged_stabilizers = " ".join(
            "*".join(f"{check.basis}{qubit}" for qubit in check.qubits)
            for check in merged_checks
        )
        parts.append(
            f"CODE {code_name} [[{rows * columns},1,{distance}]] {{\n"
            f"    LOGICAL {merged_x} {merged_z}\n    STABILIZER {merged_stabilizers}\n}}"
        )
        if use_3aux:
            merged_round, syndrome_measurements = _extraction_round_3aux(
                merged, merged_checks, gate_probability, first_basis=basis,
                measurement_probability=probability,
            )
            measurement_order = merged_checks
        else:
            merged_round = extraction_round(
                merged, merged_checks, gate_probability,
                measurement_probability=probability,
            )
            measurement_order = [
                check
                for measured_basis in ("Z", "X")
                for check in merged_checks
                if check.basis == measured_basis
            ]
            syndrome_measurements = [[index] for index in range(len(measurement_order))]
        parity = [
            measurement
            for check, measurements in zip(measurement_order, syndrome_measurements)
            if check.basis == basis and set(check.qubits) & set(seam)
            for measurement in measurements
        ]
        seam_basis = "X" if basis == "Z" else "Z"
        parity_readout = f"READOUT {targets(f'M{index}' for index in parity)}"
        body = reset(seam, seam_basis, gate_probability)
        body += merged_round
        body += [parity_readout]
        merged_port = list(range(rows * columns))
        merge_cnot = "CX 0 1" if basis == "Z" else "CX 1 0"
        parts.append(
            gadget(
                f"{code_name}Begin",
                [first, second],
                body,
                [merged_port],
                [merge_cnot, f"M{basis} 1"],
                output_code=code_name,
                syndrome_checks=not use_3aux,
            )
        )
        parts.append(
            gadget(
                f"{code_name}Round",
                [merged_port],
                merged_round,
                [merged_port],
                [],
                input_code=code_name,
                output_code=code_name,
                syndrome_checks=not use_3aux,
            )
        )
        parts.append(
            gadget(
                f"{code_name}End",
                [merged_port],
                [f"M{seam_basis}({probability}) {targets(seam)}"],
                [first, second],
                [f"R{basis} 1", merge_cnot],
                input_code=code_name,
                syndrome_checks=False,
            )
        )
        parts.append(
            compose(
                f"M{basis}{basis}",
                [
                    f"{code_name}Begin 0 1",
                    *([f"{code_name}Round 0"] * (distance - 1)),
                    f"{code_name}End 0 1",
                ],
                2,
                2,
                [f"M{basis}{basis} 0 1"],
            )
        )
        if circuit != "ladder":
            continue
        if basis == "Z":
            # The ancilla patch starts in |+>, like the seam qubits joining it.
            parts.append(
                gadget(
                    f"RX1_{code_name}Begin",
                    [first],
                    [
                        *reset(second + seam, seam_basis, gate_probability),
                        *merged_round,
                        parity_readout,
                    ],
                    [merged_port],
                    ["RX 1", "CX 0 1", "MZ 1"],
                    output_code=code_name,
                    syndrome_checks=not use_3aux,
                )
            )
            parts.append(
                compose(
                    "RX1_MZZ",
                    [
                        f"RX1_{code_name}Begin 0",
                        *([f"{code_name}Round 0"] * (distance - 1)),
                        f"{code_name}End 0 1",
                    ],
                    1,
                    2,
                    ["RX 1", "MZZ 0 1"],
                )
            )
        else:
            # The split also measures out the ancilla patch, reading its logical Z.
            ancilla_z = first[::distance]
            parts.append(
                gadget(
                    f"{code_name}End_MZ0",
                    [merged_port],
                    [
                        f"M{seam_basis}({probability}) {targets(seam)}",
                        f"MZ({probability}) {targets(first)}",
                        f"READOUT {' '.join(f'rec[-{count - qubit}]' for qubit in ancilla_z)}",
                    ],
                    [second],
                    ["RX 1", "MZ 1"],
                    input_code=code_name,
                    syndrome_checks=False,
                )
            )
            parts.append(
                compose(
                    "MXX_MZ0",
                    [
                        f"{code_name}Begin 0 1",
                        *([f"{code_name}Round 0"] * (distance - 1)),
                        f"{code_name}End_MZ0 0",
                    ],
                    2,
                    1,
                    ["MXX 0 1", "MZ 0", "CX rec[-1] 1", "SWAP 0 1"],
                )
            )

    block_ns = block_duration_ns(distance, block_seconds)
    round_ns = block_ns // distance
    if circuit == "random":
        return "\n\n".join(parts) + "\n"
    if circuit == "ladder":
        corrections = (
            """
    # MXX_MZ0 already applies the ancilla's Z readout to the target's frame.
    CONDITIONAL rec[-2] Z0 0
    CONDITIONAL rec[-3] X0 1"""
            if feedforward
            else ""
        )
        parts.append(f"""PROGRAM CNOT {{
    INPUT SurfaceCode 0
    INPUT SurfaceCode 1
    {start_annotation(0, block_ns)}
    RX1_MZZ 0 2
    {start_annotation(block_ns, block_ns)}
    MXX_MZ0 IN(2 1) OUT(1){corrections}
    OUTPUT SurfaceCode 0
    OUTPUT SurfaceCode 1
}}""")
        return "\n\n".join(parts) + "\n"
    parts.append(f"""PROGRAM CNOT {{
    INPUT SurfaceCode 0
    INPUT SurfaceCode 1
    {start_annotation(0, round_ns)}
    PrepareXNonFT 2
    {start_annotation(round_ns, block_ns)}
    MZZ 0 2
    {start_annotation(round_ns, block_ns)}
    Syndrome 1
    {start_annotation(round_ns + block_ns, block_ns)}
    MXX 2 1
    {start_annotation(round_ns + block_ns, block_ns)}
    Syndrome 0
    {start_annotation(round_ns + 2 * block_ns, round_ns)}
    MeasureZ 2
    {start_annotation(round_ns + 2 * block_ns, block_ns)}
    Syndrome 0
    {start_annotation(round_ns + 2 * block_ns, block_ns)}
    Syndrome 1
    CONDITIONAL rec[-2] Z0 0
    CONDITIONAL rec[-3] X0 1
    CONDITIONAL rec[-1] X0 1
    OUTPUT SurfaceCode 0
    OUTPUT SurfaceCode 1
}}""")
    return "\n\n".join(parts) + "\n"


def brickwall_program(
    width: int, layers: int, basis: str, seed: int, wire_stride: int = 1,
    *, distance: int = 7, block_seconds: float | None = None,
) -> str:
    """Write the brickwall with data qubit ``i`` on wire ``wire_stride * i``."""
    if width < 1 or layers < 1 or basis not in ("X", "Z") or wire_stride < 1:
        raise ValueError(
            "require width >= 1, layers >= 1, basis X or Z, and wire_stride >= 1"
        )
    rng = random.Random(seed)
    block_ns = block_duration_ns(distance, block_seconds)
    round_ns = block_ns // distance
    bits = [rng.randrange(2) for _ in range(width)]
    body = [
        f"    {start_annotation(0, block_ns)}\n"
        f"    Prepare{basis}{bit} {wire * wire_stride}"
        for wire, bit in enumerate(bits)
    ]
    for layer in range(layers):
        layer_start = (3 * layer + 1) * block_ns
        used: set[int] = set()
        for control in range(layer % 2, width - 1, 2):
            target = control + 1
            body.append(
                f"    {start_annotation(layer_start - round_ns, 3 * block_ns + round_ns)}\n"
                f"    CNOT {control * wire_stride} {target * wire_stride}"
            )
            used.update((control, target))
            if basis == "Z":
                bits[target] ^= bits[control]
            else:
                bits[control] ^= bits[target]
        for wire in range(width):
            if wire not in used:
                body.extend(
                    f"    {start_annotation(layer_start + block * block_ns, block_ns)}\n"
                    f"    Syndrome {wire * wire_stride}"
                    for block in range(3)
                )
    final_start = (3 * layers + 1) * block_ns
    body.extend(
        f"    {start_annotation(final_start, round_ns)}\n"
        f"    Measure{basis} {wire * wire_stride}" for wire in range(width)
    )
    body.extend(
        f"    ASSERT_EQ rec[-{width - wire}] {bit}" for wire, bit in enumerate(bits)
    )
    return "PROGRAM Brickwall {\n" + "\n".join(body) + "\n}\n"


def ladder_program(
    width: int, layers: int, basis: str, seed: int, wire_stride: int = 1,
    *, distance: int = 7, block_seconds: float | None = None, feedforward: bool = True,
) -> str:
    """Write ``layers`` CNOT ladders ``CX 0 1, CX 1 2, ...`` with data qubit ``i`` on wire ``wire_stride * i``.

    Every layer takes two blocks: all ZZ merges, then all XX merges. Each patch
    acts as a control before it acts as a target, so a layer applies the CNOTs
    from the last pair to the first: every target receives its control's value
    from before the layer.

    With ``feedforward=False`` the CNOT is just its two merges, so the layer
    calls them directly, the ancilla of control ``k`` on wire
    ``wire_stride * width + k``: first every ZZ merge, then every XX merge,
    each with even controls before odd ones. Gadgets that complete together
    keep this order, and a block-coordinator window waits for the windows of
    earlier gadgets whose errors touch the checks it reads. Neighbouring ZZ
    merges both reach the XX merge between them, so in the CNOTs' order, from
    the last pair to the first, each ZZ window would wait for the next one along
    the ladder. In even-then-odd order each waits for at most its two
    neighbours, which wait for none.
    """
    if width < 1 or layers < 1 or basis not in ("X", "Z") or wire_stride < 1:
        raise ValueError(
            "require width >= 1, layers >= 1, basis X or Z, and wire_stride >= 1"
        )
    rng = random.Random(seed)
    block_ns = block_duration_ns(distance, block_seconds)
    round_ns = block_ns // distance
    bits = [rng.randrange(2) for _ in range(width)]
    body = [
        f"    {start_annotation(0, block_ns)}\n"
        f"    Prepare{basis}{bit} {wire * wire_stride}"
        for wire, bit in enumerate(bits)
    ]
    for layer in range(layers):
        layer_start = (2 * layer + 1) * block_ns
        body.append(
            f"    {start_annotation(layer_start, block_ns)}\n"
            f"    Syndrome {(width - 1) * wire_stride}"
        )
        if feedforward:
            body.extend(
                f"    {start_annotation(layer_start, 2 * block_ns)}\n"
                f"    CNOT {control * wire_stride} {(control + 1) * wire_stride}"
                for control in reversed(range(width - 1))
            )
        else:
            controls = [*range(0, width - 1, 2), *range(1, width - 1, 2)]
            body.extend(
                f"    {start_annotation(layer_start, block_ns)}\n"
                f"    RX1_MZZ {control * wire_stride} {wire_stride * width + control}"
                for control in controls
            )
            body.extend(
                f"    {start_annotation(layer_start + block_ns, block_ns)}\n"
                f"    MXX_MZ0 IN({wire_stride * width + control} {(control + 1) * wire_stride}) "
                f"OUT({(control + 1) * wire_stride})"
                for control in controls
            )
        for control in reversed(range(width - 1)):
            if basis == "Z":
                bits[control + 1] ^= bits[control]
            else:
                bits[control] ^= bits[control + 1]
        body.append(
            f"    {start_annotation(layer_start + block_ns, block_ns)}\n"
            f"    Syndrome 0"
        )
    final_start = (2 * layers + 1) * block_ns
    body.extend(
        f"    {start_annotation(final_start, round_ns)}\n"
        f"    Measure{basis} {wire * wire_stride}" for wire in range(width)
    )
    body.extend(
        f"    ASSERT_EQ rec[-{width - wire}] {bit}" for wire, bit in enumerate(bits)
    )
    return "PROGRAM Ladder {\n" + "\n".join(body) + "\n}\n"


def random_program(
    width: int, layers: int, basis: str, seed: int, wire_stride: int = 1,
    *, distance: int = 7, block_seconds: float | None = None, random_layers: RandomLayers = RandomLayers(),
) -> str:
    """Write ``layers`` random one-block layers of MZZ and MXX merges on ``width`` wires without ancillas.

    Every wire is prepared in ``Prepare{basis}0`` and finally measured in
    ``basis``. Each layer scans the wires from left to right: a wire starts a
    merge of a random basis with its right neighbour with probability
    ``pair_probability``; an unpaired wire is otherwise measured in a random
    basis for one round and prepared again in that basis in the rest of the
    block with probability ``reset_probability``, or idles for a block. Layer
    ``i`` draws from the random stream ``(seed, i % period)``, so the layers
    repeat with a period of ``period``.

    The ``ASSERT_EQ`` values are those of the branch in which every random
    outcome is 0, the branch that ``sample-jit --fixed-gauge`` samples: there,
    every stabilizer the measurements fix has sign +1, so a final readout that
    the circuit determines is 0. A layer's gadgets are emitted alternately from
    left to right, every other slot first, so that a block-coordinator window
    waits for at most the windows of its two neighbours (see ``ladder_program``).
    """
    if width < 1 or layers < 1 or basis not in ("X", "Z") or wire_stride < 1 or random_layers.period < 1:
        raise ValueError("require width >= 1, layers >= 1, basis X or Z, wire_stride >= 1, and period >= 1")
    block_ns = block_duration_ns(distance, block_seconds)
    round_ns = block_ns // distance
    body = [
        f"    {start_annotation(0, block_ns)}\n    Prepare{basis}0 {wire * wire_stride}" for wire in range(width)
    ]
    for layer in range(layers):
        rng = random.Random(f"{seed}:{layer % random_layers.period}")
        start = (layer + 1) * block_ns
        slots = []
        wire = 0
        while wire < width:
            if wire + 1 < width and rng.random() < random_layers.pair_probability:
                merge = rng.choice("XZ")
                slots.append([
                    f"    {start_annotation(start, block_ns)}\n"
                    f"    M{merge}{merge} {wire * wire_stride} {(wire + 1) * wire_stride}"
                ])
                wire += 2
                continue
            if rng.random() < random_layers.reset_probability:
                reset_basis = rng.choice("XZ")
                slots.append([
                    f"    {start_annotation(start, round_ns)}\n    Measure{reset_basis} {wire * wire_stride}",
                    f"    {start_annotation(start + round_ns, block_ns - round_ns)}\n"
                    f"    Prepare{reset_basis}0 {wire * wire_stride}",
                ])
            else:
                slots.append([f"    {start_annotation(start, block_ns)}\n    Syndrome {wire * wire_stride}"])
            wire += 1
        body.extend(statement for slot in [*slots[0::2], *slots[1::2]] for statement in slot)
    final_start = (layers + 1) * block_ns
    body.extend(
        f"    {start_annotation(final_start, round_ns)}\n    Measure{basis} {wire * wire_stride}" for wire in range(width)
    )
    body.extend(f"    ASSERT_EQ rec[-{width - wire}] 0" for wire in range(width))
    return "PROGRAM Random {\n" + "\n".join(body) + "\n}\n"


def circuit_source(
    distance: int,
    probability: float,
    width: int,
    layers: int,
    basis: str,
    seed: int,
    wire_stride: int = 1,
    *,
    block_seconds: float | None = None,
    use_3aux: bool = False,
    noise: str = "circuit",
    circuit: str = "brickwall",
    feedforward: bool = True,
    random_layers: RandomLayers = RandomLayers(),
) -> str:
    program = {"ladder": ladder_program, "brickwall": brickwall_program, "random": random_program}[circuit]
    options = {"ladder": {"feedforward": feedforward}, "random": {"random_layers": random_layers}}.get(circuit, {})
    return (
        surgery_library(
            distance, probability, block_seconds, use_3aux=use_3aux, noise=noise,
            circuit=circuit, feedforward=feedforward,
        )
        + "\n"
        + program(
            width, layers, basis, seed, wire_stride, distance=distance,
            block_seconds=block_seconds, **options,
        )
    )


def _write_case_artifact(path: Path, data: bytes, max_file_bytes: int | None) -> None:
    if max_file_bytes is not None and len(data) > max_file_bytes:
        raise ValueError(f"{path} exceeds the {max_file_bytes}-byte file limit")
    path.write_bytes(data)


def compile_case(
    directory: Path,
    *,
    distance: int,
    probability: float,
    width: int,
    layers: int,
    basis: str,
    seed: int,
    export_physical: bool = True,
    block_seconds: float | None = None,
    max_file_bytes: int | None = None,
    use_3aux: bool = False,
    noise: str = "circuit",
    circuit: str = "brickwall",
    feedforward: bool = True,
    random_layers: RandomLayers = RandomLayers(),
) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    if not export_physical and (directory / "circuit.stim").exists():
        raise ValueError(
            "metadata-only compilation must not leave an existing physical circuit"
        )
    block_ns = block_duration_ns(distance, block_seconds)
    source = circuit_source(
        distance, probability, width, layers, basis, seed, block_seconds=block_seconds,
        use_3aux=use_3aux, noise=noise, circuit=circuit, feedforward=feedforward,
        random_layers=random_layers,
    )
    program_name = PROGRAM_NAMES[circuit]
    _write_case_artifact(directory / "circuit.deq", source.encode(), max_file_bytes)
    parsed = parse(source)
    library = build_jit_library(parsed, jobs=1, loss_model=NoLossModel())
    programs = {
        definition.name: definition
        for definition in parsed.definitions
        if isinstance(definition, ProgramDefinition)
    }
    codes = {
        definition.name: definition
        for definition in parsed.definitions
        if isinstance(definition, CodeDefinition)
    }
    program_defs: dict[str, object] = dict(programs)
    compiled, assertions = compile_program_for_jit(
        library, programs[program_name], program_defs, codes=codes
    )
    by_type = {item.base.gtype: item.base for item in library.gadget_types}
    epochs = {}
    for instruction, _ in compiled:
        timing = gadget_timing(instruction.gadget)
        if timing is None:
            raise ValueError("compiled workload is missing simulation timing metadata")
        # Single-layer readouts end inside the block they belong to.
        epochs[instruction.gadget.gid] = -(-timing.end // block_ns)
    library.program.extend(instruction for instruction, _ in compiled)
    _write_case_artifact(
        directory / "circuit.deq.jit", library.SerializeToString(), max_file_bytes
    )
    physical_circuit = None
    if export_physical:
        gadgets = {
            definition.name: definition
            for definition in parsed.definitions
            if isinstance(definition, GadgetDefinition)
        }
        compositions = {
            definition.name: definition
            for definition in parsed.definitions
            if isinstance(definition, ComposeDefinition)
        }
        known_names = set(gadgets) | set(compositions)
        for name, definition in compositions.items():
            inputs, body, outputs = expand_compose_circuit(
                definition, gadgets, compositions, known_names, codes
            )
            gadgets[name] = GadgetDefinition(name=name, body=[*inputs, *body, *outputs])
        physical = export_program_stim(
            library,
            gadgets,
            {key: value.name for key, value in by_type.items()},
            flatten_body,
            programs[program_name],
            [application for _, application in compiled],
            assertions,
        )
        _write_case_artifact(directory / "circuit.stim", physical.encode(), max_file_bytes)
        physical_circuit = stim.Circuit(physical)
    configuration = {
        "distance": distance,
        "probability": probability,
        "use_3aux": use_3aux,
        "noise": noise,
        "width": width,
        "layers": layers,
        "basis": basis,
        "seed": seed,
        "circuit": circuit,
        "feedforward": feedforward,
        **({"random_layers": vars(random_layers)} if circuit == "random" else {}),
        "blocks_per_layer": {"ladder": 2, "brickwall": 3, "random": 1}[circuit],
        "block_ns": block_ns,
        "ancilla_preparation_rounds": 0 if circuit == "ladder" else 1,
        "epochs": epochs,
        "gadgets": len(compiled),
        "measurements": sum(
            len(by_type[instruction.gadget.gtype].measurements)
            for instruction, _ in compiled
        ),
        "readouts": sum(
            len(by_type[instruction.gadget.gtype].readouts)
            for instruction, _ in compiled
        ),
        "gadget_names": {
            instruction.gadget.gid: by_type[instruction.gadget.gtype].name
            for instruction, _ in compiled
        },
        "assertions": assertions,
        "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "physical_circuit_exported": export_physical,
        "input_kind": "physical_stim_sampling" if export_physical else "metadata_only",
        "cnot_count": sum(
            by_type[instruction.gadget.gtype].name in ("MZZ", "RX1_MZZ")
            for instruction, _ in compiled
        ) if circuit != "random" else 0,
        "merge_count": sum(
            by_type[instruction.gadget.gtype].name in ("MZZ", "MXX", "RX1_MZZ", "MXX_MZ0")
            for instruction, _ in compiled
        ),
    }
    if physical_circuit is not None:
        if physical_circuit.num_measurements != configuration["measurements"]:
            raise ValueError("physical and logical measurement counts disagree")
        configuration["qubits"] = physical_circuit.num_qubits
    _write_case_artifact(
        directory / "configuration.json",
        (json.dumps(configuration, indent=2) + "\n").encode(),
        max_file_bytes,
    )
    return configuration


@dataclass(frozen=True, order=True)
class Cnot:
    layer: int
    control: int
    target: int


def load_circuit(case: Path) -> tuple[dict, list[int], list[Cnot], dict]:
    configuration = json.loads((case / "configuration.json").read_text())
    if (
        configuration.get("blocks_per_layer") != 3
        or configuration.get("ancilla_preparation_rounds") != 1
    ):
        raise ValueError(
            "regenerate the circuit with the one-round overlapped ancilla schedule"
        )
    source = (case / "circuit.deq").read_text()
    if hashlib.sha256(source.encode()).hexdigest() != configuration["source_sha256"]:
        raise ValueError("saved logical source does not match its recorded hash")
    programs = {
        item.name: item
        for item in parse(source).definitions
        if isinstance(item, ProgramDefinition)
    }
    macro = programs["CNOT"]
    applications = [
        (item.name, [str(target) for target in item.targets])
        for item in macro.body
        if isinstance(item, Instruction)
    ]
    expected_applications = [
        ("PrepareXNonFT", ["2"]),
        ("MZZ", ["0", "2"]),
        ("Syndrome", ["1"]),
        ("MXX", ["2", "1"]),
        ("Syndrome", ["0"]),
        ("MeasureZ", ["2"]),
        ("Syndrome", ["0"]),
        ("Syndrome", ["1"]),
    ]
    corrections = [
        (item.readout_offset, item.paulis, item.wire)
        for item in macro.body
        if isinstance(item, ConditionalCorrection)
    ]
    if applications != expected_applications or corrections != [
        (2, [("Z", 0)], 0),
        (3, [("X", 0)], 1),
        (1, [("X", 0)], 1),
    ]:
        raise ValueError("the recorded CNOT macro differs from the expected surgery")
    width, layers = configuration["width"], configuration["layers"]
    epochs = [0] * width
    preparations = [-1] * width
    gates = []
    for item in programs["Brickwall"].body:
        if isinstance(item, AssertStatement):
            continue
        if not isinstance(item, Instruction) or not all(
            isinstance(target, QubitTarget) for target in item.targets
        ):
            raise ValueError("unsupported logical program statement")
        wires = [
            target.index for target in item.targets if isinstance(target, QubitTarget)
        ]
        preparation = re.fullmatch(r"Prepare([XZ])([01])", item.name)
        if preparation:
            if len(wires) != 1 or epochs[wires[0]] != 0:
                raise ValueError("unexpected logical preparation")
            preparations[wires[0]] = int(preparation[2])
            epochs[wires[0]] = 1
        elif item.name == "CNOT":
            if len(wires) != 2 or epochs[wires[0]] != epochs[wires[1]]:
                raise ValueError("CNOT inputs are not aligned")
            epoch = epochs[wires[0]]
            if (epoch - 1) % 3:
                raise ValueError("CNOT does not begin on a three-block layer")
            gates.append(Cnot((epoch - 1) // 3, *wires))
            for wire in wires:
                epochs[wire] += 3
        elif item.name in ("Syndrome", "MeasureX", "MeasureZ"):
            if len(wires) != 1:
                raise ValueError("unexpected single-block instruction")
            epochs[wires[0]] += 1
        else:
            raise ValueError(f"unsupported logical operation: {item.name}")
    if epochs != [3 * layers + 2] * width or -1 in preparations:
        raise ValueError("logical blocks do not finish in the recorded final epoch")
    expected = [
        Cnot(layer, control, control + 1)
        for layer in range(layers)
        for control in range(layer % 2, width - 1, 2)
    ]
    if gates != expected:
        raise ValueError("saved program is not the expected parallel brickwall")
    verification = verify_expansion(case, configuration, preparations, gates)
    return configuration, preparations, gates, verification


def verify_expansion(
    case: Path, configuration: dict, preparations: list[int], gates: list[Cnot]
) -> dict:
    library = JitLibrary.FromString((case / "circuit.deq.jit").read_bytes())
    types = {item.base.gtype: item.base for item in library.gadget_types}
    ports: dict[int, list[tuple[str, int]]] = {}
    ancillas: dict[int, dict] = {}
    observed_corrections: Counter[tuple[int, int]] = Counter()
    preparation_index = 0
    final_data = []
    for instruction in library.program:
        gadget = instruction.gadget
        definition = types[gadget.gtype]
        inputs = [ports[peer.gid][peer.port] for peer in gadget.connectors]
        epoch = configuration["epochs"][str(gadget.gid)]
        if re.fullmatch(r"Prepare[XZ][01]", definition.name):
            bit = preparations[preparation_index]
            if definition.name != f"Prepare{configuration['basis']}{bit}":
                raise ValueError("expanded preparation differs from the source")
            outputs = [("data", preparation_index)]
            preparation_index += 1
        elif definition.name == "PrepareXNonFT":
            if inputs:
                raise ValueError("ancilla preparation must not have data inputs")
            outputs = [("ancilla", gadget.gid)]
            ancillas[gadget.gid] = {"begin_epoch": epoch}
        elif definition.name == "MZZ":
            if len(inputs) != 2 or inputs[0][0] != "data" or inputs[1][0] != "ancilla":
                raise ValueError("MZZ is not between a control and its ancilla")
            ancilla = ancillas[inputs[1][1]]
            if epoch != ancilla["begin_epoch"] + 1:
                raise ValueError("MZZ has incorrect connectivity or timing")
            ancilla["control"] = inputs[0][1]
            ancilla["mzz"] = gadget.gid
            outputs = inputs
        elif definition.name == "MXX":
            if len(inputs) != 2 or inputs[0][0] != "ancilla" or inputs[1][0] != "data":
                raise ValueError("MXX is not between an ancilla and target")
            ancilla = ancillas[inputs[0][1]]
            if epoch != ancilla["begin_epoch"] + 2:
                raise ValueError("MXX has incorrect timing")
            ancilla.update(target=inputs[1][1], mxx=gadget.gid)
            outputs = inputs
        elif definition.name in ("MeasureX", "MeasureZ"):
            if len(inputs) != 1:
                raise ValueError("destructive readout has multiple inputs")
            if inputs[0][0] == "ancilla":
                ancilla = ancillas[inputs[0][1]]
                if epoch != ancilla["begin_epoch"] + 3:
                    raise ValueError("ancilla readout has incorrect timing")
                ancilla["measure"] = gadget.gid
            else:
                final_data.append(inputs[0][1])
            outputs = []
        elif definition.name == "Syndrome" or definition.name.startswith("__identity_"):
            if len(inputs) != 1:
                raise ValueError("single-block operation has multiple inputs")
            outputs = inputs
        else:
            raise ValueError(f"unsupported expanded gadget: {definition.name}")
        if len(outputs) != len(definition.outputs):
            raise ValueError("expanded gadget output count disagrees with wiring")
        ports[gadget.gid] = outputs
        remote = gadget.modifier.remote_conditional_correction.remote_readouts
        if remote:
            if len(remote) != 1 or len(inputs) != 1 or inputs[0][0] != "data":
                raise ValueError("unexpected remote Pauli correction")
            observed_corrections[remote[0].gid, inputs[0][1]] += 1
    expanded = sorted(
        Cnot((item["begin_epoch"] - 1) // 3, item["control"], item["target"])
        for item in ancillas.values()
    )
    expected_corrections: Counter[tuple[int, int]] = Counter()
    for item in ancillas.values():
        expected_corrections[item["mxx"], item["control"]] += 1
        expected_corrections[item["mzz"], item["target"]] += 1
        expected_corrections[item["measure"], item["target"]] += 1
    if expanded != sorted(gates) or observed_corrections != expected_corrections:
        raise ValueError(
            "expanded CNOT or classical dependencies differ from the source"
        )
    if sorted(final_data) != list(range(configuration["width"])):
        raise ValueError("expanded final readouts do not cover every data block")
    return {
        "source_sha256": configuration["source_sha256"],
        "cnots": len(gates),
        "temporary_ancillas": len(ancillas),
        "remote_pauli_dependencies": sum(observed_corrections.values()),
        "final_data_readouts": len(final_data),
        "epochs": 3 * configuration["layers"] + 2,
        "source_and_expanded_wiring_agree": True,
    }
