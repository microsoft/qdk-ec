# Gate metadata and decomposition tables include material adapted from Stim.
# Copyright 2021 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this material except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# DEQ changes: Python metadata tables and primitive-lowering adapters.
# ThirdPartyNotices.txt at the DEQ project root and in distribution license
# metadata contains the upstream license.

# pylint: disable=invalid-name,too-many-return-statements
"""Ideal gate metadata and decomposition synchronized with Stim 1.16.0.

The registry is synchronized with Stim main at commit 79ae4f1 (Stim 1.16.0).
Stim currently has no published Windows ARM64 wheels. Supporting all DEQ target
platforms, including Windows ARM64, is essential, so we preserve Stim-format
compatibility here without depending on the ``stim`` Python package.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal, cast
from paulimer import SparsePauli

from deqagram import (
    CombinerTarget,
    Instruction,
    MeasurementRecordTarget,
    PauliTarget,
    QubitTarget,
    SweepBitTarget,
    Target,
)


@dataclass(frozen=True)
class GateData:
    """Subset of Stim's GateData API used by DEQ."""

    name: str
    aliases: tuple[str, ...]
    is_unitary: bool = False
    is_noisy_gate: bool = False
    produces_measurements: bool = False
    is_reset: bool = False
    is_single_qubit_gate: bool = False
    is_two_qubit_gate: bool = False
    takes_pauli_targets: bool = False
    takes_measurement_record_targets: bool = False
    num_parens_arguments_range: range = range(1)


@dataclass(frozen=True)
class PrimitiveTarget:
    """Qubit or relative measurement-record target of a primitive gate."""

    value: int
    kind: str = "qubit"
    inverted: bool = False

    @property
    def is_qubit_target(self) -> bool:
        return self.kind == "qubit"

    @property
    def is_measurement_record_target(self) -> bool:
        return self.kind == "record"

    @property
    def is_sweep_bit_target(self) -> bool:
        return self.kind == "sweep"

    @property
    def is_inverted_result_target(self) -> bool:
        return self.inverted

    def __str__(self) -> str:
        if self.kind == "record":
            return f"rec[{self.value}]"
        if self.kind == "sweep":
            return f"sweep[{self.value}]"
        return f"{'!' if self.inverted else ''}{self.value}"


@dataclass(frozen=True)
class PrimitiveInstruction:
    """Instruction in DEQ's ideal ``H/S/CX/M/R/MPAD`` basis."""

    name: str
    targets: tuple[PrimitiveTarget, ...] = ()
    arguments: tuple[float, ...] = ()

    @property
    def num_measurements(self) -> int:
        return len(self.targets) if self.name in {"M", "MPAD"} else 0

    def targets_copy(self) -> list[PrimitiveTarget]:
        return list(self.targets)

    def gate_args_copy(self) -> list[float]:
        return list(self.arguments)

    def __str__(self) -> str:
        arguments = ""
        if self.arguments:
            arguments = "(" + ",".join(str(value) for value in self.arguments) + ")"
        targets = " ".join(str(target) for target in self.targets)
        return f"{self.name}{arguments}{' ' if targets else ''}{targets}"


_SINGLE_UNITARY = frozenset(
    {
        "C_NXYZ",
        "C_NZYX",
        "C_XNYZ",
        "C_XYNZ",
        "C_XYZ",
        "C_ZNYX",
        "C_ZYNX",
        "C_ZYX",
        "H",
        "H_NXY",
        "H_NXZ",
        "H_NYZ",
        "H_XY",
        "H_YZ",
        "I",
        "S",
        "SQRT_X",
        "SQRT_X_DAG",
        "SQRT_Y",
        "SQRT_Y_DAG",
        "S_DAG",
        "X",
        "Y",
        "Z",
    }
)
_TWO_UNITARY = frozenset(
    {
        "CX",
        "CXSWAP",
        "CY",
        "CZ",
        "CZSWAP",
        "II",
        "ISWAP",
        "ISWAP_DAG",
        "SQRT_XX",
        "SQRT_XX_DAG",
        "SQRT_YY",
        "SQRT_YY_DAG",
        "SQRT_ZZ",
        "SQRT_ZZ_DAG",
        "SWAP",
        "SWAPCX",
        "XCX",
        "XCY",
        "XCZ",
        "YCX",
        "YCY",
        "YCZ",
    }
)
_SINGLE_MEASURE = frozenset({"M", "MR", "MRX", "MRY", "MX", "MY"})
_PAIR_MEASURE = frozenset({"MXX", "MYY", "MZZ"})
_SINGLE_RESET = frozenset({"R", "RX", "RY"})
_SINGLE_NOISE = frozenset(
    {
        "DEPOLARIZE1",
        "HERALDED_ERASE",
        "HERALDED_PAULI_CHANNEL_1",
        "I_ERROR",
        "PAULI_CHANNEL_1",
        "X_ERROR",
        "Y_ERROR",
        "Z_ERROR",
    }
)
_PAIR_NOISE = frozenset({"DEPOLARIZE2", "II_ERROR", "PAULI_CHANNEL_2"})
_OTHER = frozenset(
    {
        "DETECTOR",
        "E",
        "ELSE_CORRELATED_ERROR",
        "MPAD",
        "MPP",
        "OBSERVABLE_INCLUDE",
        "QUBIT_COORDS",
        "REPEAT",
        "SHIFT_COORDS",
        "SPP",
        "SPP_DAG",
        "TICK",
    }
)

_ALIASES: dict[str, tuple[str, ...]] = {
    "CX": ("CNOT", "CX", "ZCX"),
    "CY": ("CY", "ZCY"),
    "CZ": ("CZ", "ZCZ"),
    "CZSWAP": ("CZSWAP", "SWAPCZ"),
    "E": ("CORRELATED_ERROR", "E"),
    "H": ("H", "H_XZ"),
    "M": ("M", "MZ"),
    "MR": ("MR", "MRZ"),
    "R": ("R", "RZ"),
    "S": ("S", "SQRT_Z"),
    "S_DAG": ("SQRT_Z_DAG", "S_DAG"),
}

_ARGUMENT_RANGES: dict[str, range] = {
    "DEPOLARIZE1": range(1, 2),
    "DEPOLARIZE2": range(1, 2),
    "DETECTOR": range(256),
    "E": range(1, 2),
    "ELSE_CORRELATED_ERROR": range(1, 2),
    "HERALDED_ERASE": range(1, 2),
    "HERALDED_PAULI_CHANNEL_1": range(4, 5),
    "II_ERROR": range(256),
    "I_ERROR": range(256),
    "M": range(2),
    "MPAD": range(2),
    "MPP": range(2),
    "MR": range(2),
    "MRX": range(2),
    "MRY": range(2),
    "MX": range(2),
    "MXX": range(2),
    "MY": range(2),
    "MYY": range(2),
    "MZZ": range(2),
    "OBSERVABLE_INCLUDE": range(1, 2),
    "PAULI_CHANNEL_1": range(3, 4),
    "PAULI_CHANNEL_2": range(15, 16),
    "QUBIT_COORDS": range(256),
    "SHIFT_COORDS": range(256),
    "X_ERROR": range(1, 2),
    "Y_ERROR": range(1, 2),
    "Z_ERROR": range(1, 2),
}


def _make_gate(name: str) -> GateData:
    aliases = _ALIASES.get(name, (name,))
    is_single = (
        name in _SINGLE_UNITARY | _SINGLE_MEASURE | _SINGLE_RESET | _SINGLE_NOISE
    )
    is_two = name in _TWO_UNITARY | _PAIR_MEASURE | _PAIR_NOISE
    produces = name in _SINGLE_MEASURE | _PAIR_MEASURE | {
        "MPP",
        "MPAD",
        "HERALDED_ERASE",
        "HERALDED_PAULI_CHANNEL_1",
    }
    noisy = name in _SINGLE_NOISE | _PAIR_NOISE | _SINGLE_MEASURE | _PAIR_MEASURE | {
        "MPP",
        "E",
        "ELSE_CORRELATED_ERROR",
    }
    return GateData(
        name=name,
        aliases=aliases,
        is_unitary=name in _SINGLE_UNITARY | _TWO_UNITARY | {"SPP", "SPP_DAG"},
        is_noisy_gate=noisy,
        produces_measurements=produces,
        is_reset=name in _SINGLE_RESET | {"MR", "MRX", "MRY"},
        is_single_qubit_gate=is_single,
        is_two_qubit_gate=is_two,
        takes_pauli_targets=name
        in {
            "E",
            "ELSE_CORRELATED_ERROR",
            "MPP",
            "OBSERVABLE_INCLUDE",
            "SPP",
            "SPP_DAG",
        },
        takes_measurement_record_targets=name
        in {"CX", "CY", "CZ", "DETECTOR", "OBSERVABLE_INCLUDE", "XCZ", "YCZ"},
        num_parens_arguments_range=_ARGUMENT_RANGES.get(name, range(1)),
    )


_CANONICAL_NAMES = (
    _SINGLE_UNITARY
    | _TWO_UNITARY
    | _SINGLE_MEASURE
    | _PAIR_MEASURE
    | _SINGLE_RESET
    | _SINGLE_NOISE
    | _PAIR_NOISE
    | _OTHER
)
GATE_DATA: dict[str, GateData] = {name: _make_gate(name) for name in _CANONICAL_NAMES}
_GATE_BY_ALIAS: dict[str, GateData] = {
    alias: gate for gate in GATE_DATA.values() for alias in gate.aliases
}


def gate_data(name: str | None = None) -> GateData | dict[str, GateData]:
    """Return metadata for one gate alias or all canonical gates."""
    if name is None:
        return dict(GATE_DATA)
    try:
        return _GATE_BY_ALIAS[name.upper()]
    except KeyError:
        raise IndexError(f"Gate not found: {name!r}") from None


_PROBABILITY_GATES = frozenset(
    {
        "DEPOLARIZE1",
        "DEPOLARIZE2",
        "E",
        "ELSE_CORRELATED_ERROR",
        "HERALDED_ERASE",
        "X_ERROR",
        "Y_ERROR",
        "Z_ERROR",
    }
    | _SINGLE_MEASURE
    | _PAIR_MEASURE
    | {"MPAD", "MPP"}
)
_DISTRIBUTION_GATES = frozenset(
    {"HERALDED_PAULI_CHANNEL_1", "II_ERROR", "I_ERROR", "PAULI_CHANNEL_1", "PAULI_CHANNEL_2"}
)
# Stim accepts distributions whose probabilities exceed 1 by at most this much.
_DISTRIBUTION_SUM_TOLERANCE = 1e-7


def validate_gate_arguments(
    instruction_name: str, gate: GateData, arguments: Sequence[float]
) -> None:
    """Reject the parens arguments that Stim's parser rejects for ``gate``."""
    allowed = gate.num_parens_arguments_range
    if len(arguments) not in allowed:
        expected = (
            str(allowed.start)
            if len(allowed) == 1
            else f"between {allowed.start} and {allowed.stop - 1}"
        )
        raise ValueError(
            f"{instruction_name} takes {expected} parens arguments, got {len(arguments)}"
        )
    if gate.name in _PROBABILITY_GATES | _DISTRIBUTION_GATES and any(
        not 0 <= argument <= 1 for argument in arguments
    ):
        raise ValueError(
            f"{instruction_name} arguments must be probabilities in [0, 1], got {list(arguments)}"
        )
    if (
        gate.name in _DISTRIBUTION_GATES
        and sum(arguments) > 1 + _DISTRIBUTION_SUM_TOLERANCE
    ):
        raise ValueError(
            f"{instruction_name} probabilities must sum to at most 1, got {sum(arguments)}"
        )
    if gate.name == "OBSERVABLE_INCLUDE" and not (
        arguments[0] >= 0 and float(arguments[0]).is_integer()
    ):
        raise ValueError(
            f"OBSERVABLE_INCLUDE takes a non-negative integer index, got {arguments[0]}"
        )


def validate_inverted_targets(
    instruction_name: str, gate: GateData, has_inverted_qubit: bool
) -> None:
    """Reject inverted qubit targets on gates other than measurements, as Stim does."""
    if has_inverted_qubit and (not gate.produces_measurements or gate.name == "MPAD"):
        raise ValueError(f"{instruction_name} does not take inverted qubit targets")


def validate_distinct_pair(
    instruction_name: str, first: object | None, second: object | None
) -> None:
    """Reject a two-qubit target pair that names the same target twice.

    Like Stim, an inverted target differs from its plain qubit.
    """
    if first is not None and first == second:
        raise ValueError(
            f"{instruction_name} requires distinct targets in each target pair, "
            f"got {first} twice"
        )


def validate_instruction(instruction: Instruction, gate: GateData) -> None:
    """Reject the argument and target errors that Stim's parser rejects."""
    validate_gate_arguments(
        instruction.name, gate, [float(argument) for argument in instruction.arguments]
    )
    validate_inverted_targets(
        instruction.name,
        gate,
        any(
            isinstance(target, QubitTarget) and target.inverted
            for target in instruction.targets
        ),
    )
    if gate.is_two_qubit_gate:
        targets = instruction.targets
        for first, second in zip(targets[::2], targets[1::2]):
            validate_distinct_pair(
                instruction.name,
                str(first) if isinstance(first, QubitTarget) else None,
                str(second) if isinstance(second, QubitTarget) else None,
            )


# Each template item is (primitive opcode, local target indexes). Repeated local
# indexes intentionally represent repeated applications (e.g. S^3).
_UNITARY_DECOMPOSITIONS: dict[str, tuple[tuple[str, tuple[int, ...]], ...]] = {
    "I": (),
    "II": (),
    "H": (("H", (0,)),),
    "S": (("S", (0,)),),
    "S_DAG": (("S", (0, 0, 0)),),
    "X": (("H", (0,)), ("S", (0, 0)), ("H", (0,))),
    "Y": (("H", (0,)), ("S", (0, 0)), ("H", (0,)), ("S", (0, 0))),
    "Z": (("S", (0, 0)),),
    "C_NXYZ": (("S", (0, 0, 0)), ("H", (0,)), ("S", (0, 0))),
    "C_NZYX": (("S", (0, 0)), ("H", (0,)), ("S", (0, 0, 0))),
    "C_XNYZ": (("S", (0,)), ("H", (0,))),
    "C_XYNZ": (("S", (0,)), ("H", (0,)), ("S", (0, 0))),
    "C_XYZ": (("S", (0, 0, 0)), ("H", (0,))),
    "C_ZNYX": (("H", (0,)), ("S", (0, 0, 0))),
    "C_ZYNX": (("S", (0, 0)), ("H", (0,)), ("S", (0,))),
    "C_ZYX": (("H", (0,)), ("S", (0,))),
    "H_NXY": (("S", (0,)), ("H", (0,)), ("S", (0, 0)), ("H", (0,))),
    "H_NXZ": (("S", (0, 0)), ("H", (0,)), ("S", (0, 0))),
    "H_NYZ": (("S", (0, 0)), ("H", (0,)), ("S", (0,)), ("H", (0,))),
    "H_XY": (("H", (0,)), ("S", (0, 0)), ("H", (0,)), ("S", (0,))),
    "H_YZ": (("H", (0,)), ("S", (0,)), ("H", (0,)), ("S", (0, 0))),
    "SQRT_X": (("H", (0,)), ("S", (0,)), ("H", (0,))),
    "SQRT_X_DAG": (("H", (0,)), ("S", (0, 0, 0)), ("H", (0,))),
    "SQRT_Y": (("S", (0, 0)), ("H", (0,))),
    "SQRT_Y_DAG": (("H", (0,)), ("S", (0, 0))),
    "CX": (("CX", (0, 1)),),
    "CXSWAP": (("CX", (1, 0, 0, 1)),),
    "CY": (("S", (1, 1, 1)), ("CX", (0, 1)), ("S", (1,))),
    "CZ": (("H", (1,)), ("CX", (0, 1)), ("H", (1,))),
    "CZSWAP": (("H", (0,)), ("CX", (0, 1, 1, 0)), ("H", (1,))),
    "ISWAP": (("H", (0,)), ("CX", (0, 1, 1, 0)), ("H", (1,)), ("S", (1, 0))),
    "ISWAP_DAG": (
        ("H", (0,)),
        ("CX", (0, 1, 1, 0)),
        ("H", (1,)),
        ("S", (1, 0, 1, 0, 1, 0)),
    ),
    "SQRT_XX": (("H", (0,)), ("CX", (0, 1)), ("H", (1,)), ("S", (0, 1)), ("H", (0, 1))),
    "SQRT_XX_DAG": (
        ("H", (0,)),
        ("CX", (0, 1)),
        ("H", (1,)),
        ("S", (0, 1, 0, 1, 0, 1)),
        ("H", (0, 1)),
    ),
    "SQRT_YY": (
        ("S", (0, 1, 0, 1, 0, 1)),
        ("H", (0,)),
        ("CX", (0, 1)),
        ("H", (1,)),
        ("S", (0, 1)),
        ("H", (0, 1)),
        ("S", (0, 1)),
    ),
    "SQRT_YY_DAG": (
        ("S", (0, 0, 0, 1)),
        ("H", (0,)),
        ("CX", (0, 1)),
        ("H", (1,)),
        ("S", (0, 1)),
        ("H", (0, 1)),
        ("S", (0, 1, 1, 1)),
    ),
    "SQRT_ZZ": (("H", (1,)), ("CX", (0, 1)), ("H", (1,)), ("S", (0, 1))),
    "SQRT_ZZ_DAG": (
        ("H", (1,)),
        ("CX", (0, 1)),
        ("H", (1,)),
        ("S", (0, 1, 0, 1, 0, 1)),
    ),
    "SWAP": (("CX", (0, 1, 1, 0, 0, 1)),),
    "SWAPCX": (("CX", (0, 1, 1, 0)),),
    "XCX": (("H", (0,)), ("CX", (0, 1)), ("H", (0,))),
    "XCY": (("S", (1, 1, 1)), ("H", (0,)), ("CX", (0, 1)), ("H", (0,)), ("S", (1,))),
    "XCZ": (("CX", (1, 0)),),
    "YCX": (("S", (0, 0, 0)), ("H", (0,)), ("CX", (0, 1)), ("H", (0,)), ("S", (0,))),
    "YCY": (
        ("S", (0, 1, 0, 1, 0, 1)),
        ("H", (0,)),
        ("CX", (0, 1)),
        ("H", (0,)),
        ("S", (0, 1)),
    ),
    "YCZ": (("S", (0, 0, 0)), ("CX", (1, 0)), ("S", (0,))),
}


def _primitive_target(target: Target) -> PrimitiveTarget:
    if isinstance(target, QubitTarget):
        return PrimitiveTarget(target.index, inverted=target.inverted)
    if isinstance(target, MeasurementRecordTarget):
        return PrimitiveTarget(-target.offset, kind="record")
    if isinstance(target, SweepBitTarget):
        return PrimitiveTarget(target.index, kind="sweep")
    raise ValueError(f"unsupported primitive target: {target!r}")


def _emit_template_groups(
    template: Iterable[tuple[str, tuple[int, ...]]],
    groups: list[list[Target]],
) -> list[PrimitiveInstruction]:
    result: list[PrimitiveInstruction] = []
    for opcode, local_indexes in template:
        targets = tuple(
            _primitive_target(group[index])
            for group in groups
            for index in local_indexes
        )
        result.append(PrimitiveInstruction(opcode, targets))
    return result


def _disjoint_segments(groups: list[list[Target]]) -> list[list[list[Target]]]:
    segments: list[list[list[Target]]] = []
    current: list[list[Target]] = []
    used: set[int] = set()
    for group in groups:
        qubits = {
            target.index
            for target in group
            if isinstance(target, (QubitTarget, PauliTarget))
        }
        if current and qubits & used:
            segments.append(current)
            current = []
            used.clear()
        current.append(group)
        used.update(qubits)
    if current:
        segments.append(current)
    return segments


def _apply_template(
    name: str, targets: Sequence[PrimitiveTarget]
) -> list[PrimitiveInstruction]:
    """Apply a one-qubit decomposition template to each target in parallel."""
    if not targets:
        return []
    return [
        PrimitiveInstruction(
            opcode, tuple(target for target in targets for _ in local_indexes)
        )
        for opcode, local_indexes in _UNITARY_DECOMPOSITIONS[name]
    ]


def _decompose_pauli_product(
    group: list[PauliTarget], opcode: str
) -> list[PrimitiveInstruction]:
    """Rotate one Pauli product like Stim: basis change, parity onto the pivot, S."""
    product, inverted = _normalized_pauli_product(group)
    if not product:
        return []
    x_change = _apply_template(
        "H", [PrimitiveTarget(qubit) for pauli, qubit in product if pauli == "X"]
    )
    y_change = _apply_template(
        "H_YZ", [PrimitiveTarget(qubit) for pauli, qubit in product if pauli == "Y"]
    )
    pivot = PrimitiveTarget(product[0][1])
    controls = [PrimitiveTarget(qubit) for _, qubit in product[1:]]
    parity = (
        [
            PrimitiveInstruction(
                "CX", tuple(target for control in controls for target in (control, pivot))
            )
        ]
        if controls
        else []
    )
    count = 3 if (opcode == "SPP_DAG") ^ inverted else 1
    rotation = PrimitiveInstruction("S", (pivot,) * count)
    return [*x_change, *y_change, *parity, rotation, *parity, *y_change, *x_change]


def _normalized_pauli_product(
    group: list[PauliTarget],
) -> tuple[list[tuple[str, int]], bool]:
    pauli = SparsePauli.identity()
    for target in group:
        character = cast(Literal["X", "Y", "Z"], target.pauli)
        term = SparsePauli({target.index: character})
        if target.inverted:
            term = -term
        pauli *= term
    if pauli.phase not in {1, -1}:
        raise ValueError("Pauli product is anti-Hermitian")
    return [(pauli[qubit], qubit) for qubit in pauli.support], pauli.phase == -1


def _decompose_mpp(
    groups: list[list[PauliTarget]], arguments: tuple[float, ...]
) -> list[PrimitiveInstruction]:
    result: list[PrimitiveInstruction] = []
    merged: set[int] = set()
    h_targets: list[PrimitiveTarget] = []
    y_targets: list[PrimitiveTarget] = []
    cx_targets: list[PrimitiveTarget] = []
    measurement_targets: list[PrimitiveTarget] = []

    def flush() -> None:
        if not measurement_targets:
            return
        x_change = _apply_template("H", h_targets)
        y_change = _apply_template("H_YZ", y_targets)
        parity = [PrimitiveInstruction("CX", tuple(cx_targets))] if cx_targets else []
        result.extend([*x_change, *y_change, *parity])
        result.append(PrimitiveInstruction("M", tuple(measurement_targets), arguments))
        result.extend([*parity, *y_change, *x_change])
        merged.clear()
        h_targets.clear()
        y_targets.clear()
        cx_targets.clear()
        measurement_targets.clear()

    for group in groups:
        product, inverted = _normalized_pauli_product(group)
        if not product:
            flush()
            result.append(
                PrimitiveInstruction(
                    "MPAD", (PrimitiveTarget(int(inverted)),), arguments
                )
            )
            continue
        support = {qubit for _, qubit in product}
        if support & merged:
            flush()
        merged.update(support)
        pivot = product[0][1]
        measurement_targets.append(PrimitiveTarget(pivot, inverted=inverted))
        for pauli, qubit in product:
            target = PrimitiveTarget(qubit)
            if pauli == "X":
                h_targets.append(target)
            elif pauli == "Y":
                y_targets.append(target)
            if qubit != pivot:
                cx_targets.extend((target, PrimitiveTarget(pivot)))
    flush()
    return result


def _decompose_pair_measurement(
    name: str,
    group: list[Target],
    arguments: tuple[float, ...],
) -> list[PrimitiveInstruction]:
    first = _primitive_target(group[0])
    second = _primitive_target(group[1])
    inverted = first.inverted ^ second.inverted
    measured_first = PrimitiveTarget(first.value, inverted=inverted)
    measured_second = PrimitiveTarget(second.value, inverted=inverted)
    cx = PrimitiveInstruction(
        "CX", (PrimitiveTarget(first.value), PrimitiveTarget(second.value))
    )
    if name == "MXX":
        h = PrimitiveInstruction("H", (PrimitiveTarget(first.value),))
        return [cx, h, PrimitiveInstruction("M", (measured_first,), arguments), h, cx]
    if name == "MZZ":
        return [cx, PrimitiveInstruction("M", (measured_second,), arguments), cx]
    s_both = PrimitiveInstruction(
        "S", (PrimitiveTarget(first.value), PrimitiveTarget(second.value))
    )
    s_second_twice = PrimitiveInstruction(
        "S", (PrimitiveTarget(second.value), PrimitiveTarget(second.value))
    )
    h_first = PrimitiveInstruction("H", (PrimitiveTarget(first.value),))
    return [
        s_both,
        cx,
        s_second_twice,
        h_first,
        PrimitiveInstruction("M", (measured_first,), arguments),
        h_first,
        cx,
        s_both,
    ]


def _merge_parallel_decompositions(
    decompositions: list[list[PrimitiveInstruction]],
) -> list[PrimitiveInstruction]:
    if not decompositions:
        return []
    result: list[PrimitiveInstruction] = []
    for stage in zip(*decompositions, strict=True):
        name = stage[0].name
        arguments = stage[0].arguments
        if any(
            operation.name != name or operation.arguments != arguments
            for operation in stage[1:]
        ):
            raise ValueError("parallel decompositions have incompatible stages")
        result.append(
            PrimitiveInstruction(
                name,
                tuple(target for operation in stage for target in operation.targets),
                arguments,
            )
        )
    return result


def _decompose_single_measurements(
    gate: GateData,
    groups: list[list[Target]],
    arguments: tuple[float, ...],
) -> list[PrimitiveInstruction]:
    targets = [group[0] for group in groups]
    if not all(isinstance(target, QubitTarget) for target in targets):
        raise ValueError(f"{gate.name} requires qubit targets")
    qubit_targets = [target for target in targets if isinstance(target, QubitTarget)]
    basis = {
        "M": "Z",
        "MR": "Z",
        "MX": "X",
        "MRX": "X",
        "MY": "Y",
        "MRY": "Y",
    }[gate.name]
    primitives = tuple(PrimitiveTarget(target.index) for target in qubit_targets)
    measured = tuple(
        PrimitiveTarget(target.index, inverted=target.inverted)
        for target in qubit_targets
    )
    result: list[PrimitiveInstruction] = []
    if basis == "X":
        result.append(PrimitiveInstruction("H", primitives))
    elif basis == "Y":
        result.extend(
            (
                PrimitiveInstruction(
                    "S", tuple(target for target in primitives for _ in range(3))
                ),
                PrimitiveInstruction("H", primitives),
            )
        )
    result.append(PrimitiveInstruction("M", measured, arguments))
    if gate.name.startswith("MR"):
        result.append(PrimitiveInstruction("R", primitives))
    if basis in {"X", "Y"}:
        result.append(PrimitiveInstruction("H", primitives))
    if basis == "Y":
        result.append(PrimitiveInstruction("S", primitives))
    return result


def _decompose_resets(
    gate: GateData, groups: list[list[Target]]
) -> list[PrimitiveInstruction]:
    targets = tuple(_primitive_target(group[0]) for group in groups)
    result = [PrimitiveInstruction("R", targets)]
    if gate.name in {"RX", "RY"}:
        result.append(PrimitiveInstruction("H", targets))
    if gate.name == "RY":
        result.append(PrimitiveInstruction("S", targets))
    return result


def split_pauli_targets(
    targets: Iterable[Target], *, instruction_name: str = "Pauli-product instruction"
) -> list[list[PauliTarget]]:
    """Split ordered Pauli targets into products joined by single ``*`` tokens.

    Preserve repeated terms and inversion flags for the caller's algebraic
    validation. Empty input yields no products; leading, repeated or trailing
    combiners, non-Pauli targets and negative indices raise ``ValueError``.
    """
    groups: list[list[PauliTarget]] = []
    current: list[PauliTarget] = []
    combined = False
    for target in targets:
        if isinstance(target, CombinerTarget):
            if not current or combined:
                raise ValueError(
                    f"{instruction_name} requires Pauli-product targets joined by a single '*'"
                )
            combined = True
            continue
        if not isinstance(target, PauliTarget) or target.index < 0:
            raise ValueError(
                f"{instruction_name} requires Pauli-product targets with non-negative indices; "
                f"got {target!r}"
            )
        if current and not combined:
            groups.append(current)
            current = []
        current.append(target)
        combined = False
    if combined:
        raise ValueError(
            f"{instruction_name} requires Pauli-product targets after the final '*'"
        )
    if current:
        groups.append(current)
    return groups


def _groups(instruction: Instruction, gate: GateData) -> list[list[Target]]:
    if gate.name == "MPAD":
        return [[target] for target in instruction.targets]
    if gate.takes_pauli_targets:
        return [
            list(group)
            for group in split_pauli_targets(
                instruction.targets, instruction_name=instruction.name
            )
        ]
    size = 2 if gate.is_two_qubit_gate else 1
    if size == 1 and not gate.is_single_qubit_gate:
        return [list(instruction.targets)]
    if len(instruction.targets) % size:
        raise ValueError(f"{instruction.name} requires target groups of size {size}")
    return [
        instruction.targets[index : index + size]
        for index in range(0, len(instruction.targets), size)
    ]


def decompose_instruction(instruction: Instruction) -> list[PrimitiveInstruction]:
    """Decompose one ideal instruction into ``H/S/CX/M/R/MPAD`` primitives."""
    gate = gate_data(instruction.name)
    assert isinstance(gate, GateData)
    validate_instruction(instruction, gate)
    if gate.name == "MPP":
        return _decompose_mpp(
            split_pauli_targets(instruction.targets, instruction_name=instruction.name),
            tuple(instruction.arguments),
        )
    if gate.name in {"SPP", "SPP_DAG"}:
        pauli_result: list[PrimitiveInstruction] = []
        for pauli_group in split_pauli_targets(
            instruction.targets, instruction_name=instruction.name
        ):
            pauli_result.extend(_decompose_pauli_product(pauli_group, gate.name))
        return pauli_result
    groups = _groups(instruction, gate)
    result: list[PrimitiveInstruction] = []
    # Like Stim, a qubit repeated within one instruction starts a new
    # segment, so each target group is applied in order.
    if gate.name in _UNITARY_DECOMPOSITIONS:
        for segment in _disjoint_segments(groups):
            result.extend(
                _emit_template_groups(_UNITARY_DECOMPOSITIONS[gate.name], segment)
            )
        return result
    if gate.name in _SINGLE_MEASURE:
        for segment in _disjoint_segments(groups):
            result.extend(
                _decompose_single_measurements(
                    gate, segment, tuple(instruction.arguments)
                )
            )
        return result
    if gate.name in _SINGLE_RESET:
        for segment in _disjoint_segments(groups):
            result.extend(_decompose_resets(gate, segment))
        return result
    if gate.name in _PAIR_MEASURE:
        for segment in _disjoint_segments(groups):
            result.extend(
                _merge_parallel_decompositions(
                    [
                        _decompose_pair_measurement(
                            gate.name, group, tuple(instruction.arguments)
                        )
                        for group in segment
                    ]
                )
            )
        return result

    for group in groups:
        if gate.name == "MPAD":
            target = group[0]
            assert isinstance(target, QubitTarget)
            result.append(
                PrimitiveInstruction("MPAD", (PrimitiveTarget(target.index),))
            )
        elif gate.is_noisy_gate or gate.name in {
            "DETECTOR",
            "OBSERVABLE_INCLUDE",
            "QUBIT_COORDS",
            "SHIFT_COORDS",
            "TICK",
            "REPEAT",
        }:
            continue
        else:
            raise ValueError(f"no ideal decomposition for {gate.name}")
    return result


def instruction_num_measurements(instruction: Instruction) -> int:
    """Return the number of measurement results produced by an instruction."""
    gate = gate_data(instruction.name)
    assert isinstance(gate, GateData)
    validate_instruction(instruction, gate)
    if not gate.produces_measurements:
        return 0
    if gate.name in {"MPP", "SPP", "SPP_DAG"}:
        return (
            len(
                split_pauli_targets(
                    instruction.targets, instruction_name=instruction.name
                )
            )
            if gate.name == "MPP"
            else 0
        )
    if gate.name in _PAIR_MEASURE:
        return len(instruction.targets) // 2
    return len(instruction.targets)
