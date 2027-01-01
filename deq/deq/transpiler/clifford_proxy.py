"""Exact native sampling of ``@CLIFFORD_PROXY`` gadgets from Clifford analysis.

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

from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass
from functools import reduce
from operator import xor

from binar import BitMatrix, BitVector, EchelonForm, null_space
from paulimer import OutcomeCompleteSimulation, SparsePauli, UnitaryOpcode

import deq.proto.deq_jit_pb2 as jit_pb
from deqagram import (
    CodeDefinition,
    GadgetDefinition,
    GadgetStatement,
)
from deq.circuit.metadata import PROXY_ROTATIONS_KEY, PROXY_OUTPUT_KEY, MetadataValue
from deq.transpiler.circuits.faults import (
    ErrorProjectionContext,
    MechanismFlips,
    build_error_row_from_flips,
    build_port_paulis,
    propagate_pauli_mechanisms,
)
from deq.transpiler.circuits.gauss_sum import bits, gauss_sum
from deq.transpiler.circuits.lowering import (
    DecomposedBody,
    apply_decomposed_instructions,
    build_decomposed_body,
    flatten_body,
    is_clifford_proxy,
    is_non_clifford_gate,
    is_quarter_pi_rotation,
)
from deq.transpiler.jit_transpiler import Check

_X_COLUMN, _Z_COLUMN = 0, 1


@dataclass(frozen=True)
class _Outcome:
    """The measured value ``branches . r + parity`` for uniformly random bits ``r``."""

    branches: int
    parity: bool

    def __xor__(self, other: _Outcome) -> _Outcome:
        return _Outcome(self.branches ^ other.branches, self.parity ^ other.parity)


def _apply(
    simulation: OutcomeCompleteSimulation, body: DecomposedBody, before_rotation: Callable[[SparsePauli], None]
) -> Sequence[int]:
    """Apply the proxy circuit, with ``before_rotation`` called for the axis of each rotation, and return the records."""
    records: Sequence[int] = ()
    start = 0
    for rotation in body.proxy_rotations:
        segment = body.instructions[start : rotation.boundary]
        records = apply_decomposed_instructions(simulation, segment, records).measurement_outcomes
        before_rotation(rotation.axis)
        start = rotation.boundary
    return apply_decomposed_instructions(simulation, body.instructions[start:], records).measurement_outcomes


def _simulate(
    body: DecomposedBody, final_paulis: Sequence[SparsePauli], *, measure_axes: bool
) -> tuple[list[_Outcome], list[_Outcome], list[_Outcome]]:
    """Return the outcomes of the axes (if measured), the records, and ``final_paulis``."""
    simulation = OutcomeCompleteSimulation(body.qubit_count)
    axes: list[int] = []

    def measure(axis: SparsePauli) -> None:
        if measure_axes:
            axes.append(simulation.measure(axis))

    records = _apply(simulation, body, measure)
    finals = [simulation.measure(pauli) for pauli in final_paulis]
    rows = simulation.outcome_matrix.sparse_rows()
    shifts = simulation.outcome_shift

    def outcomes(measured: Iterable[int]) -> list[_Outcome]:
        return [_Outcome(sum(1 << branch for branch in rows[index]), bool(shifts[index])) for index in measured]

    return outcomes(axes), outcomes(records), outcomes(finals)


def _null_space(vectors: Sequence[Sequence[int]], column_count: int) -> list[list[int]]:
    """A basis of the sets of sparse ``vectors`` whose sum is zero."""
    return null_space(BitMatrix.from_sparse_rows(vectors, len(vectors), column_count).T).sparse_rows()


def _find_biased_records(
    body: DecomposedBody, axis_flips: Sequence[MechanismFlips], checks: Iterable[Collection[int]]
) -> list[int] | None:
    """Find records outside the span of ``checks`` whose parity native rotations may bias.

    The native expectation of a parity is a sum over sets of axes that flip it, inserted into the proxy circuit. A term
    vanishes unless the parity times these axes is a stabilizer. This looks for such a set among all axes that flip
    anything, ``axis_flips``, so that it may also find an unbiased parity. Pauli faults only change signs, so a parity without such a set
    is uniform for all of them. Auxiliary qubits in ``|+>`` that control the axes show whether there is one: their
    final state then determines the parity, whose ``branches`` are a sum of those of the signs of that state.

    The output needs no look of its own. Its stabilizers are products of records by the unfinished checks. In ``T|+>``,
    neither the logical X nor Y is uniform, so all logical operators are stabilizers times some axes.
    """
    simulation = OutcomeCompleteSimulation(body.qubit_count + len(body.proxy_rotations))
    auxiliaries = enumerate(axis_flips, body.qubit_count)

    def couple(axis: SparsePauli) -> None:
        auxiliary, flips = next(auxiliaries)
        if flips.flipped_real or flips.flipped_output_stabilizers or flips.flipped_frame_columns:
            simulation.apply_unitary(UnitaryOpcode.Hadamard, [auxiliary])
            simulation.apply_pauli(axis, controlled_by=SparsePauli.z(auxiliary))

    records = _apply(simulation, body, couple)
    for qubit in range(body.qubit_count):
        outcome = simulation.measure(SparsePauli.z(qubit))
        simulation.apply_conditional_pauli(SparsePauli.x(qubit), [outcome])
    rows = simulation.outcome_matrix.sparse_rows()
    branches = [rows[record] for record in records]
    certain = _null_space(branches, simulation.branch_bit_count)
    known = [*map(list, checks), *certain]
    span = EchelonForm(BitMatrix.from_sparse_rows(known, len(known), len(records)).T)
    for members in _null_space([*branches, *simulation.sign_matrix.sparse_rows()], simulation.branch_bit_count):
        parity = [record in members for record in range(len(records))]
        if span.solve(BitVector(parity)) is None:
            return [record for record, is_member in enumerate(parity) if is_member]
    return None


def _gauss_sum_sign(phases: Sequence[int], couplings: Sequence[int], half_power: int) -> bool | None:
    """Whether the :func:`gauss_sum` is ``-2**(half_power/2)``; ``None`` unless it is ``+-`` that value."""
    total = gauss_sum(phases, couplings)
    if total is None or total[0] % 4 or total[1] != half_power:
        return None
    return total[0] == 4


def _native_flip(axes: Sequence[_Outcome]) -> bool | None:
    """Whether native rotations about ``axes`` negate a parity they all anticommute with.

    ``None`` if the native value of that parity is random.
    """
    if not axes:
        return False
    branch_count = max(axis.branches.bit_length() for axis in axes)
    branches = BitMatrix.from_sparse_rows([bits(axis.branches) for axis in axes], len(axes), branch_count)
    stabilizers = null_space(branches.T)
    overlaps = stabilizers @ stabilizers.T
    return _gauss_sum_sign(
        [len(row) ^ 2 * reduce(xor, (axes[index].parity for index in row)) for row in stabilizers.sparse_rows()],
        [sum(1 << index for index in row if index != own) for own, row in enumerate(overlaps.sparse_rows())],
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
        "branches": [*bits(axis.branches)],
        "parity": axis.parity,
    }


def _members(members: Iterable[int]) -> str:
    return " ".join(f"m{index}" for index in sorted(members))


def _describe(members: Iterable[int]) -> str:
    return f"CHECK {_members(members)}"


@dataclass(frozen=True)
class CliffordProxyAnalysis:
    """The commuting rotation axes of one ``@CLIFFORD_PROXY`` gadget.

    ``proxy_outcomes`` covers the measurement records, then the output stabilizers.
    """

    gadget_name: str
    body: DecomposedBody
    axes: list[_Outcome]
    axis_flips: list[MechanismFlips]
    output: _MagicOutput | None
    proxy_outcomes: list[_Outcome]
    record_count: int

    @property
    def noiseless_output_frame(self) -> set[int] | None:
        """Logical columns of the output's Pauli frame relative to ``T|+>``, if there is an output."""
        return self.output.noiseless_frame if self.output else None

    def _proxy_outcome(self, members: Collection[int]) -> tuple[_Outcome, list[_Outcome]]:
        """Return the noiseless parity of ``members`` in the proxy circuit, and the axes that flip it."""
        sensitive = []
        for axis, flips in zip(self.axes, self.axis_flips):
            flipped = flips.flipped_real.union(self.record_count + index for index in flips.flipped_output_stabilizers)
            if len(flipped.intersection(members)) % 2:
                sensitive.append(axis)
        return reduce(xor, (self.proxy_outcomes[member] for member in members), _Outcome(0, False)), sensitive

    def _parities(self, members: Collection[int]) -> tuple[bool | None, bool | None]:
        """Return the noiseless parity of ``members`` in the proxy circuit and in the native one, ``None`` if random."""
        proxy, sensitive = self._proxy_outcome(members)
        if proxy.branches:
            return None, None
        flip = _native_flip(sensitive)
        return proxy.parity, None if flip is None else proxy.parity ^ flip

    def _native_parity(self, members: Collection[int], description: str) -> bool:
        parity = self._parities(members)[1]
        if parity is None:
            raise ValueError(
                f"GADGET {self.gadget_name!r}: {description} is random without noise under the native rotations or "
                f"in their Clifford proxy; @CLIFFORD_PROXY needs deterministic checks and deterministic readouts that "
                f"depend on the rotations"
            )
        return parity

    def native_readout(self, index: int, members: Collection[int]) -> _Outcome:
        """Return the noiseless value of a readout, which has to be certain if it depends on the rotations."""
        proxy, sensitive = self._proxy_outcome(members)
        return _Outcome(0, self._native_parity(members, f"READOUT #{index}")) if sensitive else proxy

    def native_checks(self, checks: Iterable[Check]) -> list[Check]:
        """Return ``checks`` with their noiseless parity under the native rotations."""
        return [(members, self._native_parity(members, _describe(members))) for members, _ in checks]

    def proxy_checks(self, checks: Iterable[Check]) -> list[Check]:
        """Return ``checks``, as a user wrote them for the native rotations, with their parity in the proxy circuit.

        Random checks stay as they are, for the check plugin or :meth:`native_checks` to reject.
        """
        converted = []
        for members, parity in checks:
            proxy, native = self._parities(members)
            if native is not None and parity != native:
                raise ValueError(
                    f"GADGET {self.gadget_name!r}: {_describe(members)} {'needs' if native else 'must not have'} FLIP "
                    f"to state its noiseless parity under the native rotations"
                )
            converted.append((members, parity if proxy is None else proxy))
        return converted

    def reject_biased_records(self, finished_checks: Iterable[Check]) -> None:
        """Raise if the rotations may bias records beyond the checks, as ``sample_jit`` draws these uniformly."""
        records = _find_biased_records(self.body, self.axis_flips, [members for members, _ in finished_checks])
        if records is not None:
            raise ValueError(
                f"GADGET {self.gadget_name!r}: the native rotations may bias the parity of {_members(records)}, which is "
                f"not a check, so that @CLIFFORD_PROXY may not sample it exactly (some harmless gadgets are rejected, "
                f"too). Write rotations that add up to a Clifford gate as this gate, and correct random outcomes with "
                f"measurement-controlled gates before the rotations"
            )

    def sampling_metadata(self, context: ErrorProjectionContext) -> dict[str, MetadataValue]:
        """Return the gadget metadata from which ``sample_jit`` draws native outcomes."""
        if any(context.physical_correction_by_logical.values()):
            raise ValueError(
                f"GADGET {self.gadget_name!r}: @CLIFFORD_PROXY does not support measurement-controlled frame "
                f"corrections of the OUTPUT port; apply byproducts as measurement-controlled gates"
            )
        rows = [
            build_error_row_from_flips(
                site_name="CLIFFORD_PROXY",
                site_pauli=SparsePauli.identity(),
                probability=0,  # pytestmut: skip[num.shift] -- only the flips of these rows are used
                flips=flips,
                context=context,
            )
            for flips in self.axis_flips
        ]
        for index, members in enumerate(context.readout_measurement_sets):
            self.native_readout(index, members)
        metadata: dict[str, MetadataValue] = {
            PROXY_ROTATIONS_KEY: [_rotation_metadata(axis, row) for axis, row in zip(self.axes, rows)]
        }
        if self.output is not None:
            metadata[PROXY_OUTPUT_KEY] = {
                **_rotation_metadata(self.output.axis, None),
                "residual": [_X_COLUMN],
                "odd_turn_frame": [*self.output.odd_turn_frame],
            }
        return metadata


def analyze_clifford_proxy(gadget: GadgetDefinition, codes: dict[str, CodeDefinition]) -> CliffordProxyAnalysis | None:
    """Analyze the rotations of ``gadget``; ``None`` if it has none or is not marked ``@CLIFFORD_PROXY``.

    Raises ``ValueError`` if the native outcomes cannot be sampled exactly.
    """
    flat_body = flatten_body(list(gadget.body))
    if not is_clifford_proxy(gadget) or not any(map(is_non_clifford_gate, flat_body)):
        return None
    return analyze_native_body(gadget, codes, flat_body)


def analyze_native_body(
    gadget: GadgetDefinition, codes: dict[str, CodeDefinition], flat_body: list[GadgetStatement]
) -> CliffordProxyAnalysis:
    """Analyze the rotations of one view of ``gadget``, whether it is marked ``@CLIFFORD_PROXY`` or not."""

    def unsupported(reason: str) -> ValueError:
        return ValueError(f"GADGET {gadget.name!r}: @CLIFFORD_PROXY {reason}")

    if gadget.input_ports:
        raise unsupported("does not support INPUT ports")
    for statement in flat_body:
        if is_non_clifford_gate(statement) and not is_quarter_pi_rotation(statement):
            raise unsupported(
                f"supports only non-Clifford gates that rotate by pi/4 or -pi/4: T, T_DAG, TPP, TPP_DAG, and R_X, R_Y, "
                f"R_Z, R_XX, R_YY, R_ZZ, R_PAULI with angle 0.25 or -0.25; got '{statement}'"
            )
    ports = gadget.output_ports
    if len(ports) > 1 or any(len(codes[port.code_name].logicals) != 1 for port in ports):
        raise unsupported("supports at most one OUTPUT port, with one logical qubit")

    body = build_decomposed_body(flat_body, clifford_proxy=True)
    output_stabilizers, frame_columns = build_port_paulis(ports, codes, body.qubit_count)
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

    logical_z = [frame_columns[_Z_COLUMN]] if ports else []
    measured_axes, _, measured_z = _simulate(body, logical_z, measure_axes=True)
    axes = [
        _Outcome(axis.branches, axis.parity ^ rotation.is_inverse)
        for axis, rotation in zip(measured_axes, body.proxy_rotations)
    ]
    output = None
    if ports:
        sensitive = [axis for axis, flips in zip(axes, axis_flips) if _X_COLUMN in flips.flipped_frame_columns]
        output = _find_magic_output(body, frame_columns[_X_COLUMN], logical_z[0], measured_z[0], sensitive)
        if output is None:
            raise unsupported(
                "needs the OUTPUT port to hold a noiseless logical Pauli times T|+>; "
                "apply byproducts as measurement-controlled gates"
            )
    _, records, stabilizers = _simulate(body, output_stabilizers, measure_axes=False)
    return CliffordProxyAnalysis(
        gadget_name=gadget.name,
        body=body,
        axes=axes,
        axis_flips=axis_flips,
        output=output,
        proxy_outcomes=[*records, *stabilizers],
        record_count=len(records),
    )
