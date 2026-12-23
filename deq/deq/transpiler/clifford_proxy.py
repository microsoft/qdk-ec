"""Exact native sampling of ``@CLIFFORD_PROXY`` rotations from Clifford analysis.

A rotation by ``pi/4`` about a Pauli axis ``Q``, such as ``T``, is analyzed as its
*proxy*, the Clifford rotation by ``pi/2``, times a residual rotation about ``Q``.
A Pauli fault keeps its proxy footprint and inverts the residual rotations whose
axes it anticommutes with. Inverting one adds a rotation by twice its angle, which
is Clifford for ``pi/4`` only. If the axes, pushed to the end of the gadget, commute
(`Kim, arXiv:2612.09313 <https://arxiv.org/abs/2612.09313>`_), the outcomes of a
set ``U`` of inverted rotations are the XOR of the footprints of ``Q_g`` over ``g``
with ``v_g = 1``, for a uniformly random ``v`` satisfying

    v . b = |b| / 2 + sum(parity_g for g in b)    (mod 2)

for every ``b`` within ``U`` that is flipped together by some checks and whose
axes multiply to a stabilizer of the proxy state. Measuring every axis gives
``Q_g = branches_g . r + parity_g`` for random bits ``r``, so ``b`` is such a
stabilizer exactly when its ``branches`` cancel. The gadget stores footprint,
``branches`` and ``parity`` per rotation; ``deq_runtime.sample_jit`` draws ``v``.

An output port must hold a logical Pauli times ``T|+>``. Undoing its rotation
about ``Z_L`` leaves a stabilizer state, so that rotation is added to the list
(``proxy_output``) and the logical state is again a random Pauli frame.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from functools import reduce
from operator import xor

from binar import BitMatrix, null_space
from paulimer import OutcomeCompleteSimulation, SparsePauli

import deq.proto.deq_jit_pb2 as jit_pb
from deqagram import (
    CodeDefinition,
    ConditionalStatement,
    GadgetDefinition,
    Instruction,
    OutputPort,
    PropagateStatement,
    ReadoutStatement,
    VirtualLogicalStatement,
)
from deq.circuit.metadata import PROXY_ROTATIONS_KEY, PROXY_OUTPUT_KEY, MetadataValue
from deq.transpiler.circuits.faults import (
    ErrorProjectionContext,
    MechanismFlips,
    build_error_row_from_flips,
    build_port_paulis,
    propagate_pauli_mechanisms,
)
from deq.transpiler.circuits.lowering import (
    DecomposedBody,
    apply_decomposed_instructions,
    build_decomposed_body,
    flatten_body,
    is_clifford_proxy,
    max_qubit_index,
)
from deq.transpiler.circuits.metadata import NON_CLIFFORD_INSTRUCTIONS
from deq.transpiler.jit_transpiler import Check

_X_COLUMN, _Z_COLUMN = 0, 1


@dataclass(frozen=True)
class _Outcome:
    """The measured value ``branches . r + parity`` for uniformly random bits ``r``."""

    branches: int
    parity: bool

    def __xor__(self, other: _Outcome) -> _Outcome:
        return _Outcome(self.branches ^ other.branches, self.parity ^ other.parity)


def _bits(mask: int) -> list[int]:
    return [index for index in range(mask.bit_length()) if mask >> index & 1]


def _simulate(
    body: DecomposedBody, final_paulis: Sequence[SparsePauli], *, measure_axes: bool
) -> tuple[list[_Outcome], list[_Outcome], list[_Outcome]]:
    """Return the outcomes of the axes (if measured), the records, and ``final_paulis``."""
    simulation = OutcomeCompleteSimulation(body.qubit_count)
    axes: list[int] = []
    records: Sequence[int] = ()
    start = 0
    for rotation in body.proxy_rotations if measure_axes else ():
        segment = body.instructions[start : rotation.boundary]
        records = apply_decomposed_instructions(simulation, segment, records).measurement_outcomes
        axes.append(simulation.measure(rotation.axis))
        start = rotation.boundary
    records = apply_decomposed_instructions(simulation, body.instructions[start:], records).measurement_outcomes
    finals = [simulation.measure(pauli) for pauli in final_paulis]
    rows = simulation.outcome_matrix.sparse_rows()
    shifts = simulation.outcome_shift

    def outcomes(measured: Iterable[int]) -> list[_Outcome]:
        return [_Outcome(sum(1 << branch for branch in rows[index]), bool(shifts[index])) for index in measured]

    return outcomes(axes), outcomes(records), outcomes(finals)


def _gauss_sum_sign(phases: list[int], couplings: list[int], half_power: int) -> bool | None:
    """Whether ``sum(i**q(x)) == -2**(half_power/2)``; ``None`` unless it is ``+-`` that value.

    ``q(x) = sum(phases[j] x_j) + 2 sum(couplings[j]>>k & 1 for j < k with x_j = x_k = 1)``
    over all bit vectors ``x``. Each step sums over one or two variables exactly.
    """
    phases, couplings = list(phases), list(couplings)
    remaining = set(range(len(phases)))
    eighth_turns = 0
    while remaining:
        first = max(remaining, key=lambda index: phases[index] % 2)
        remaining.remove(first)
        if phases[first] % 2:
            turn = 1 if phases[first] == 1 else -1
            half_power -= 1
            eighth_turns += turn
            neighbors = couplings[first]
            for index in _bits(neighbors):
                phases[index] = (phases[index] - turn) % 4
                couplings[index] ^= neighbors ^ (1 << index) ^ (1 << first)
            continue
        half_power -= 2
        if not couplings[first]:
            if phases[first]:
                return None
            continue
        second = couplings[first].bit_length() - 1
        remaining.remove(second)
        pair = 1 << first | 1 << second
        first_neighbors, second_neighbors = couplings[first] & ~pair, couplings[second] & ~pair
        eighth_turns += phases[first] * phases[second]
        for index in _bits(first_neighbors | second_neighbors):
            in_first, in_second = first_neighbors >> index & 1, second_neighbors >> index & 1
            phases[index] = (
                phases[index] + in_second * phases[first] + in_first * phases[second] + 2 * in_first * in_second
            ) % 4
            couplings[index] &= ~pair
            couplings[index] ^= in_first * second_neighbors ^ in_second * first_neighbors
            couplings[index] &= ~(1 << index)
    if half_power or eighth_turns % 4:
        return None
    return eighth_turns % 8 == 4


def _native_flip(axes: Sequence[_Outcome]) -> bool | None:
    """Whether native rotations about ``axes`` negate a parity they all anticommute with.

    ``None`` if the native value of that parity is random.
    """
    branch_count = max((axis.branches.bit_length() for axis in axes), default=0)
    branches = BitMatrix.from_sparse_rows([_bits(axis.branches) for axis in axes], len(axes), branch_count)
    stabilizers = [set(row) for row in null_space(branches.T).sparse_rows()]
    return _gauss_sum_sign(
        [(len(row) + 2 * sum(axes[index].parity for index in row)) % 4 for row in stabilizers],
        [
            sum(len(row & other) % 2 << index for index, other in enumerate(stabilizers) if other is not row)
            for row in stabilizers
        ],
        len(axes),
    )


@dataclass(frozen=True)
class _MagicOutput:
    """The output state as a logical Pauli times ``T|+>``.

    An odd number of quarter turns about ``Z_L`` is compared after applying the
    frame ``odd_turn_frame``. Frames are sets of flipped logical columns.
    """

    axis: _Outcome
    odd_turn_frame: list[int]
    noiseless_frame: set[int]


def _find_magic_output(
    body: DecomposedBody,
    logical_x: SparsePauli,
    logical_z: SparsePauli,
    measured_z: _Outcome,
    sensitive: Sequence[_Outcome],
) -> _MagicOutput | None:
    """Find the rotation about ``Z_L`` that takes the native output to an ``X_L`` eigenstate.

    ``measured_z`` is ``logical_z`` measured with the axes; ``sensitive`` are the axes that flip ``X_L``.
    """
    for logical, is_y in ((SparsePauli("", 1) * logical_x * logical_z, True), (logical_x, False)):
        [proxy] = _simulate(body, [logical], measure_axes=False)[2]
        for is_inverse in (False, True):
            axis = _Outcome(measured_z.branches, measured_z.parity ^ is_inverse)
            negated = None if proxy.branches else _native_flip([*sensitive, axis])
            if negated is not None:
                is_minus = proxy.parity ^ negated ^ (is_y and not is_inverse)
                flipped_columns = {_X_COLUMN: is_minus, _Z_COLUMN: is_y != is_inverse}
                return _MagicOutput(
                    axis=axis,
                    odd_turn_frame=[_X_COLUMN, _Z_COLUMN] if is_y else [_Z_COLUMN],
                    noiseless_frame={column for column, is_flipped in flipped_columns.items() if is_flipped},
                )
    return None


def _rotation_metadata(axis: _Outcome, row: jit_pb.JitGadgetType.Error | None) -> dict[str, MetadataValue]:
    row = row or jit_pb.JitGadgetType.Error()
    return {
        "finished": list(row.finished_checks),
        "unfinished": list(row.unfinished_checks),
        "readouts": list(row.base.readout_flips),
        "residual": list(row.base.residual),
        "branches": [*_bits(axis.branches)],
        "parity": axis.parity,
    }


@dataclass(frozen=True)
class CliffordProxyAnalysis:
    """The commuting ``@CLIFFORD_PROXY`` axes of one gadget.

    ``proxy_outcomes`` covers the measurement records, then the output stabilizers.
    """

    gadget_name: str
    axes: list[_Outcome]
    axis_flips: list[MechanismFlips]
    output: _MagicOutput | None
    proxy_outcomes: list[_Outcome]
    record_count: int

    @property
    def noiseless_output_frame(self) -> set[int] | None:
        """Logical columns of the output's Pauli frame relative to ``T|+>``, if there is an output."""
        return self.output.noiseless_frame if self.output else None

    def _native_parity(self, members: Collection[int], description: str) -> bool:
        proxy = reduce(xor, (self.proxy_outcomes[member] for member in members), _Outcome(0, False))
        sensitive = []
        for axis, flips in zip(self.axes, self.axis_flips, strict=True):
            flipped = flips.flipped_real.union(self.record_count + index for index in flips.flipped_output_stabilizers)
            if len(flipped.intersection(members)) % 2:
                sensitive.append(axis)
        flip = None if proxy.branches else _native_flip(sensitive)
        if flip is None:
            raise ValueError(
                f"GADGET {self.gadget_name!r}: {description} is random without noise under the native rotations; "
                f"@CLIFFORD_PROXY needs deterministic checks and deterministic readouts that depend on the rotations"
            )
        return proxy.parity ^ flip

    def native_checks(self, checks: Iterable[Check]) -> list[Check]:
        """Return ``checks`` with their noiseless parity under the native rotations."""
        return [
            (members, self._native_parity(members, "CHECK " + " ".join(f"m{index}" for index in sorted(members))))
            for members, _ in checks
        ]

    def sampling_metadata(self, context: ErrorProjectionContext) -> dict[str, MetadataValue]:
        """Return the gadget metadata from which ``sample_jit`` draws native outcomes."""
        if any(context.physical_correction_by_logical.values()):
            raise ValueError(
                f"GADGET {self.gadget_name!r}: @CLIFFORD_PROXY does not support measurement-controlled frame "
                f"corrections of the OUTPUT port; apply byproducts as measurement-controlled gates"
            )
        rows = [
            build_error_row_from_flips(
                site_name="CLIFFORD_PROXY", site_pauli=SparsePauli.identity(), probability=0, flips=flips, context=context
            )
            for flips in self.axis_flips
        ]
        for readout in sorted({index for row in rows if row for index in row.base.readout_flips}):
            self._native_parity(context.readout_measurement_sets[readout], f"READOUT #{readout}")
        metadata: dict[str, MetadataValue] = {
            PROXY_ROTATIONS_KEY: [_rotation_metadata(axis, row) for axis, row in zip(self.axes, rows, strict=True)]
        }
        if self.output is not None:
            metadata[PROXY_OUTPUT_KEY] = {
                **_rotation_metadata(self.output.axis, None),
                "residual": [_X_COLUMN],
                "odd_turn_frame": [*self.output.odd_turn_frame],
            }
        return metadata


def validate_magic_action(gadget: GadgetDefinition) -> None:
    """Check that the ACTION of a gadget with ``@CLIFFORD_PROXY`` rotations declares what its analysis certifies.

    :func:`analyze_clifford_proxy` only accepts an output port that holds ``T|+>`` in the Pauli frame that it
    returns. That is the channel ``RX 0  T 0``, so no other ACTION can be verified.
    """
    assert gadget.action is not None
    for statement in flatten_body(list(gadget.body)):
        if isinstance(statement, (ReadoutStatement, VirtualLogicalStatement, ConditionalStatement, PropagateStatement)):
            raise ValueError(
                f"GADGET {gadget.name!r} ACTION: {str(statement)!r} cannot be verified with @CLIFFORD_PROXY rotations"
            )
    match flatten_body(gadget.action):
        case [Instruction() as reset, Instruction() as rotation, OutputPort() as port] if (
            [str(reset), str(rotation)] == [f"{name} {port.qubit_indices[0]}" for name in ("RX", "T")]
            and len(port.qubit_indices) == 1
            and [port.code_name] == [physical.code_name for physical in gadget.output_ports]
        ):
            return
    raise ValueError(
        f"GADGET {gadget.name!r} ACTION: with @CLIFFORD_PROXY rotations, only the preparation of a magic state "
        f"can be verified: RX 0  T 0  OUTPUT <code> 0"
    )


def analyze_clifford_proxy(gadget: GadgetDefinition, codes: dict[str, CodeDefinition]) -> CliffordProxyAnalysis | None:
    """Analyze the ``@CLIFFORD_PROXY`` rotations of ``gadget``; ``None`` if it has none.

    Raises ``ValueError`` if the native outcomes cannot be sampled exactly.
    """
    flat_body = flatten_body(list(gadget.body))
    if not any(map(is_clifford_proxy, flat_body)):
        return None

    def unsupported(reason: str) -> ValueError:
        return ValueError(f"GADGET {gadget.name!r}: @CLIFFORD_PROXY {reason}")

    if gadget.input_ports:
        raise unsupported("does not support INPUT ports")
    for statement in flat_body:
        if (
            isinstance(statement, Instruction)
            and statement.name.upper() in NON_CLIFFORD_INSTRUCTIONS
            and not is_clifford_proxy(statement)
        ):
            raise unsupported(f"must mark every non-Clifford gate, but {str(statement)!r} is unmarked")
    ports = gadget.output_ports
    if len(ports) > 1 or any(len(codes[port.code_name].logicals) != 1 for port in ports):
        raise unsupported("supports at most one OUTPUT port, with one logical qubit")

    body = build_decomposed_body(flat_body)
    output_stabilizers, frame_columns = build_port_paulis(ports, codes, max_qubit_index(flat_body) + 1)
    axis_flips = propagate_pauli_mechanisms(
        [(rotation.boundary, rotation.axis) for rotation in body.proxy_rotations],
        body,
        output_stabilizers,
        frame_columns,
    )
    if any(flips.inverted_rotations or _Z_COLUMN in flips.flipped_frame_columns for flips in axis_flips):
        raise unsupported(
            "rotations must commute with each other, and with the output's logical Z, at the gadget's end"
        )

    logicals = frame_columns[:2]
    measured_axes, _, measured_z = _simulate(body, logicals[_Z_COLUMN:], measure_axes=True)
    axes = [
        _Outcome(axis.branches, axis.parity ^ rotation.is_inverse)
        for axis, rotation in zip(measured_axes, body.proxy_rotations, strict=True)
    ]
    output = None
    if ports:
        sensitive = [
            axis for axis, flips in zip(axes, axis_flips, strict=True) if _X_COLUMN in flips.flipped_frame_columns
        ]
        output = _find_magic_output(body, logicals[_X_COLUMN], logicals[_Z_COLUMN], measured_z[0], sensitive)
        if output is None:
            raise unsupported(
                "needs the OUTPUT port to hold a noiseless logical Pauli times T|+>; "
                "apply byproducts as measurement-controlled gates"
            )
    _, records, stabilizers = _simulate(body, output_stabilizers, measure_axes=False)
    return CliffordProxyAnalysis(gadget.name, axes, axis_flips, output, [*records, *stabilizers], len(records))
