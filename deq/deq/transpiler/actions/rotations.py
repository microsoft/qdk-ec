"""Verify the ACTION of a gadget with ``@CLIFFORD_PROXY`` rotations on its native circuit.

The gadget and its ACTION are simulated separately, by the phased outcome-complete
simulation of `Kliuchnikov et al., arXiv:2603.24717
<https://arxiv.org/abs/2603.24717>`_. It writes a rotation about ``P`` as a sum of
two branches, the identity and ``P``, and returns the state of every branch with its
exact phase. That paper compares circuits for all angles at once, which needs a
one-to-one match of their rotations. A fault-tolerant gadget implements one logical
rotation with many physical ones, and only at the exact angle. Hence this module
sums the branches with their weights at ``pi/4``.

For every product of logical Paulis of the output and of readouts, the sum gives the
exact expectation value, an element of ``Q(sqrt(2))``. These values determine the
joint distribution of the readouts and the output state. They have to be those of the
ACTION, up to one constant Pauli frame. In addition, every stabilizer of the output
code needs the value that the gadget's checks derive from its measurements. The logical
Paulis alone would miss an error that they commute with. The ACTION's output has to be pure for given
readouts. A mixture can only equal a pure state if all of its components do, so the
comparison holds for every combination of measurement outcomes, not just on average.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property, reduce
from itertools import product
from math import sqrt
from operator import xor

from binar import BitMatrix
from deqagram import (
    CodeDefinition,
    GadgetDefinition,
    GadgetStatement,
    Instruction,
    PauliTarget,
    PreselectStatement,
    PropagateStatement,
    QubitTarget,
    ReadoutStatement,
)
from paulimer import PhasedOutcomeCompleteSimulation, SparsePauli

import deq.proto.deq_bin_pb2 as pb
import deq.proto.util_pb2 as util_pb
from deq.transpiler.actions.validation import _action_gadget
from deq.transpiler.circuits.faults import build_port_paulis
from deq.transpiler.circuits.gates import decompose_instruction
from deq.transpiler.circuits.gauss_sum import bits, gauss_sum
from deq.transpiler.circuits.lowering import (
    apply_decomposed_instructions,
    flatten_body,
    is_quarter_pi_rotation,
    max_qubit_index,
    quarter_pi_rotations,
)
from deq.transpiler.circuits.metadata import (
    ANNOTATION_INSTRUCTIONS,
    NOISE_INSTRUCTIONS_ALL,
    NON_CLIFFORD_INSTRUCTIONS,
)

RESETS = frozenset({"R", "RX", "RY", "RZ"})
MAX_TABLE_BITS = 12
"""The expectation values of ``k`` logical qubits and ``r`` readouts are ``2**(2k + r)``."""
MAX_INCOMPATIBLE_BITS = 16
"""Rotations whose axes do not commute at the end of the circuit cost up to a factor of two each."""

Expectation = tuple[Fraction, Fraction]
"""``(a, b)`` stands for ``a + b sqrt(2)``."""
Parity = tuple[Sequence[int], bool]
"""The parity of some measurement records, and whether it is inverted."""


def _parity(mask: int) -> int:
    return mask.bit_count() % 2


def _rows(matrix: BitMatrix) -> list[int]:
    return [sum(1 << column for column in row) for row in matrix.sparse_rows()]


class _Span:
    """The images of some vectors under a linear map, with a preimage for each, and the kernel."""

    def __init__(self, pairs: Iterable[tuple[int, int]]):
        """``pairs`` lists the image of each vector and the vector."""
        self.pivots: dict[int, tuple[int, int]] = {}
        self.kernel: list[int] = []
        for image, vector in pairs:
            while image and image.bit_length() in self.pivots:
                pivot_image, pivot_vector = self.pivots[image.bit_length()]
                image, vector = image ^ pivot_image, vector ^ pivot_vector
            if image:
                self.pivots[image.bit_length()] = image, vector
            else:
                self.kernel.append(vector)

    def preimage(self, image: int) -> int | None:
        vector = 0
        while image:
            if image.bit_length() not in self.pivots:
                return None
            pivot_image, pivot_vector = self.pivots[image.bit_length()]
            image, vector = image ^ pivot_image, vector ^ pivot_vector
        return vector


def _sum_over_affine_space(exponent: Callable[[int], int], origin: int, basis: Sequence[int]) -> tuple[int, int] | None:
    """:func:`gauss_sum` of ``i**exponent(v)`` over ``v`` in ``origin + span(basis)``, for a quadratic ``exponent``."""
    constant = exponent(origin)
    phases = [exponent(origin ^ vector) - constant for vector in basis]
    couplings = [0] * len(basis)
    for j, first in enumerate(basis):
        for k, second in enumerate(basis[:j]):
            if (exponent(origin ^ first ^ second) - phases[j] - phases[k] - constant) % 4:
                couplings[j] |= 1 << k
                couplings[k] |= 1 << j
    total = gauss_sum(phases, couplings)
    return None if total is None else (total[0] + 2 * constant, total[1])


@dataclass(frozen=True)
class NativeCircuit:
    """A circuit without inputs, simulated with its rotations by ``+-pi/4``.

    Branch ``r`` has the state ``i**(p.r) (-1)**(r.B.r + s.r) R|A r>``. Its bits are the random outcomes and,
    for every rotation, whether the axis is applied. ``rotations`` maps the latter to whether the angle is negative.
    """

    simulation: PhasedOutcomeCompleteSimulation
    rotations: dict[int, bool]
    rotation_outcomes: frozenset[int]
    records: tuple[int, ...]

    @staticmethod
    def simulate(statements: Sequence[GadgetStatement], outputs: Sequence[int]) -> NativeCircuit:
        """Simulate the instructions of a flattened body without noise. Every qubit has to be reset before its first use."""
        simulation = PhasedOutcomeCompleteSimulation(max(max_qubit_index(statements), *outputs, -1) + 1)
        prepared: set[int] = set()
        rotations: dict[int, bool] = {}
        rotation_outcomes = []
        records: Sequence[int] = ()
        for statement in statements:
            if not isinstance(statement, Instruction):
                continue
            name = statement.name.upper()
            if name in NOISE_INSTRUCTIONS_ALL or name in ANNOTATION_INSTRUCTIONS:
                continue
            if name != "MPAD":
                qubits = {target.index for target in statement.targets if isinstance(target, (QubitTarget, PauliTarget))}
                if name in RESETS:
                    prepared |= qubits
                _require_prepared(qubits - prepared)
            if name in NON_CLIFFORD_INSTRUCTIONS:
                if not is_quarter_pi_rotation(statement):
                    raise ValueError(f"'{statement}' is not a rotation by pi/4 or -pi/4")
                for axis, is_inverse in quarter_pi_rotations(statement):
                    rotations[simulation.branch_bit_count] = is_inverse
                    rotation_outcomes.append(simulation.outcome_count)
                    simulation.apply_symbolic_pauli_exp(axis, simulation.allocate_symbolic_angle())
            else:
                gate = Instruction(name=statement.name, arguments=statement.arguments, targets=statement.targets)
                records = apply_decomposed_instructions(
                    simulation, decompose_instruction(gate), records
                ).measurement_outcomes
        _require_prepared(set(outputs) - prepared)
        return NativeCircuit(simulation, rotations, frozenset(rotation_outcomes), tuple(records))

    @cached_property
    def _outcomes(self) -> list[int]:
        return _rows(self.simulation.outcome_matrix)

    @cached_property
    def _signs(self) -> list[int]:
        return _rows(self.simulation.sign_matrix)

    @cached_property
    def _quadratic(self) -> list[int]:
        return _rows(self.simulation.quadratic_phase_matrix)

    @cached_property
    def _symmetric(self) -> list[int]:
        return [a ^ b for a, b in zip(self._quadratic, _rows(self.simulation.quadratic_phase_matrix.T), strict=True)]

    @cached_property
    def _linear_phases(self) -> tuple[int, int]:
        """``p`` and ``s``."""
        vectors = self.simulation.linear_i_phase, self.simulation.linear_sign_phase
        i_phase, sign_phase = (sum(1 << bit for bit in range(len(vector)) if vector[bit]) for vector in vectors)
        return i_phase, sign_phase

    @cached_property
    def _revealed(self) -> list[int]:
        """What the environment learns about each branch bit: the signs of the state, then the outcomes."""
        outcomes = [row for index, row in enumerate(self._outcomes) if index not in self.rotation_outcomes]
        columns = [0] * self.simulation.branch_bit_count
        for position, row in enumerate([*self._signs, *outcomes]):
            for bit in bits(row):
                columns[bit] |= 1 << position
        return columns

    def expectation(self, observable: SparsePauli, records: Iterable[int], is_flipped: bool = False) -> Expectation:
        """The expectation value of ``observable`` times the parity of ``records``, averaged over all outcomes.

        Each term pairs a branch ``r`` with ``r + d``. Both have to give the same outcomes, and the observable has to
        take one state to the other. The phase of the pair depends on ``r`` as ``(-1)**(signs(d) . r)``. A random bit
        averages to zero if its sign is set. The two values of a rotation bit ``g`` have amplitudes ``cos(pi/8)`` and
        ``-+i sin(pi/8)``. Their sum is 1 if neither its sign nor ``d_g`` is set, ``1/sqrt(2)`` if only the sign is,
        ``+-i/sqrt(2)`` if both are, and otherwise zero.
        """
        preimage = self.simulation.clifford.preimage_of(observable)
        shift = sum(1 << qubit for qubit in preimage.support if preimage[qubit] in "XY")
        measured = [self.records[record] for record in records]
        base_signs = reduce(xor, (self._outcomes[outcome] for outcome in measured), 0)
        for qubit in preimage.support:
            if preimage[qubit] in "YZ":
                base_signs ^= self._signs[qubit]
        half_turns = is_flipped + sum(bool(self.simulation.outcome_shift[outcome]) for outcome in measured)
        i_phase, sign_phase = self._linear_phases

        def signs(difference: int) -> int:
            result = i_phase if _parity(i_phase & difference) else 0
            return reduce(xor, (self._symmetric[bit] for bit in bits(difference)), result)

        def exponent(difference: int) -> int:
            quadratic = sum(_parity(self._quadratic[bit] & difference) for bit in bits(difference))
            turns = sum(-1 if is_inverse else 1 for bit, is_inverse in self.rotations.items() if difference >> bit & 1)
            return (
                int(preimage.exponent) + turns - _parity(i_phase & difference)
                + 2 * (half_turns + quadratic + _parity(sign_phase & difference))
            ) % 4

        count = self.simulation.branch_bit_count
        rotation_bits = sum(1 << bit for bit in self.rotations)
        random_bits = (1 << count) - 1 ^ rotation_bits
        offset = len(self._signs) + len(self._outcomes)
        pairs = _Span(
            (self._revealed[bit] | (signs(1 << bit) & random_bits) << offset, 1 << bit) for bit in range(count)
        )
        start = pairs.preimage(shift | (base_signs & random_bits) << offset)
        if start is None:
            return Fraction(0), Fraction(0)
        by_sign = _Span((signs(difference) & rotation_bits, difference) for difference in pairs.kernel)
        varying = [difference for _, difference in by_sign.pivots.values()]
        if len(varying) > MAX_INCOMPATIBLE_BITS:
            raise ValueError("too many rotations do not commute at the end of the circuit")
        total = [Fraction(0)] * 4  # Coefficients of the powers of exp(i pi/4).
        for choice in product((0, 1), repeat=len(varying)):
            point = reduce(xor, (vector for chosen, vector in zip(choice, varying) if chosen), start)
            weighted = (signs(point) ^ base_signs) & rotation_bits
            unweighted = rotation_bits & ~weighted
            allowed = _Span((difference & unweighted, difference) for difference in by_sign.kernel)
            correction = allowed.preimage(point & unweighted)
            if correction is None:
                continue
            term = _sum_over_affine_space(exponent, point ^ correction, allowed.kernel)
            if term is None:
                continue
            eighth_turns, half_power = term[0], term[1] - weighted.bit_count()
            # sqrt(2) = w - w**3 for w = exp(i pi/4).
            for turns, sign in ((1, 1), (3, -1)) if half_power % 2 else ((0, 1),):
                power, half = (eighth_turns + turns) % 8, Fraction(2) ** (half_power // 2)
                total[power % 4] += -sign * half if power >= 4 else sign * half
        rational, root, imaginary, other_root = total
        assert not imaginary and other_root == -root, "a Hermitian observable has a real expectation value"
        return rational, root


def _require_prepared(unprepared: Iterable[int]) -> None:
    if qubits := sorted(unprepared):
        raise ValueError(f"qubit {qubits[0]} is used before it is reset by {', '.join(sorted(RESETS))}")


def _squared(value: Expectation) -> Expectation:
    rational, root = value
    return rational**2 + 2 * root**2, 2 * rational * root


def _sum(values: Iterable[Expectation]) -> Expectation:
    rationals, roots = zip(*values, strict=True)
    return sum(rationals, Fraction(0)), sum(roots, Fraction(0))


def _expectations(
    circuit: NativeCircuit, columns: Sequence[SparsePauli], readouts: Sequence[Parity]
) -> dict[tuple[int, int], Expectation]:
    """Keys are the sets of logical columns (``LX0, LZ0, LX1, ...``) and of readouts, as bit masks."""
    table = {}
    for logicals in range(1 << len(columns)):
        observable = SparsePauli.identity()
        for qubit in range(0, len(columns), 2):
            if logicals >> qubit & 3 == 3:
                observable *= SparsePauli("i")  # i X Z = Y
            for column in (qubit, qubit + 1):
                if logicals >> column & 1:
                    observable *= columns[column]
        for selected in range(1 << len(readouts)):
            chosen = [readouts[index] for index in bits(selected)]
            records = [record for measurements, _ in chosen for record in measurements]
            is_flipped = _parity(sum(is_flipped for _, is_flipped in chosen))
            table[logicals, selected] = circuit.expectation(observable, records, bool(is_flipped))
    return table


def _describe(key: tuple[int, int], value: Expectation) -> str:
    logicals, readouts = key
    factors = [f"L{'XZ'[column % 2]}{column // 2}" for column in bits(logicals)] + [f"R{index}" for index in bits(readouts)]
    return f"<{'*'.join(factors)}> = {float(value[0]) + float(value[1]) * sqrt(2):.4g}"


def verify_native_action(
    gadget: GadgetDefinition,
    codes: dict[str, CodeDefinition],
    readouts: Sequence[pb.GadgetType.Readout],
    readout_propagation: util_pb.BitMatrix,
    output_stabilizers: Sequence[Parity],
) -> set[int]:
    """Return the Pauli frame in which the native circuit of ``gadget`` implements its ACTION.

    The frame is the set of flipped logical columns of the output, the same for all measurement outcomes.
    ``output_stabilizers`` tells for every stabilizer of the output how the measurements determine its value.
    Raises ``ValueError`` if there is none.
    """
    try:
        return _verify(gadget, codes, readouts, readout_propagation, output_stabilizers)
    except ValueError as error:
        raise ValueError(f"GADGET {gadget.name!r} ACTION: {error}") from error


def _verify(
    gadget: GadgetDefinition,
    codes: dict[str, CodeDefinition],
    readouts: Sequence[pb.GadgetType.Readout],
    readout_propagation: util_pb.BitMatrix,
    output_stabilizers: Sequence[Parity],
) -> set[int]:
    action = _action_gadget(gadget, codes)
    for statement in flatten_body(gadget.body):
        if isinstance(statement, (PropagateStatement, PreselectStatement)) or (
            isinstance(statement, ReadoutStatement) and statement.auto
        ):
            raise ValueError(f"'{statement}' is not supported with @CLIFFORD_PROXY rotations")
    if gadget.input_ports or len(gadget.output_ports) > 1:
        raise ValueError("a gadget with @CLIFFORD_PROXY rotations needs no INPUT port and at most one OUTPUT port")

    action_body = flatten_body(action.body)
    action_outputs = [qubit for port in action.output_ports for qubit in port.qubit_indices]
    if 2 * len(action_outputs) + len(readouts) > MAX_TABLE_BITS:
        raise ValueError("too many logical qubits and readouts to verify with @CLIFFORD_PROXY rotations")
    circuit = NativeCircuit.simulate(action_body, action_outputs)
    if len(circuit.records) != len(readouts):
        raise ValueError(f"the ACTION has {len(circuit.records)} measurements, but the gadget has {len(readouts)} readouts")
    paulis = [pauli(qubit) for qubit in action_outputs for pauli in (SparsePauli.x, SparsePauli.z)]
    expected = _expectations(circuit, paulis, [([index], False) for index in range(len(readouts))])
    purity = _sum(_squared(value) for value in expected.values())
    weight = _sum(_squared(value) for (logicals, _), value in expected.items() if not logicals)
    if purity != tuple(part * 2 ** len(action_outputs) for part in weight):
        raise ValueError("the output of the ACTION has to be a pure state for given measurement outcomes")

    qubit_count = max(max_qubit_index(list(gadget.body)), 0) + 1
    stabilizers, columns = build_port_paulis(gadget.output_ports, codes, qubit_count)
    flips = {row for row, column in zip(readout_propagation.i, readout_propagation.j) if column == readout_propagation.cols - 1}
    parities: list[Parity] = [(list(readout.measurement_indices), index in flips) for index, readout in enumerate(readouts)]
    outputs = [qubit for port in gadget.output_ports for qubit in port.qubit_indices]
    signs: set[tuple[int, bool]] = set()  # Sets of logical columns, and whether the gadget has the opposite sign.
    for for_simulate in (False, True):
        body = flatten_body(gadget.body, for_simulate=for_simulate)
        circuit = NativeCircuit.simulate(body, outputs)
        for index, (stabilizer, (records, is_inverted)) in enumerate(zip(stabilizers, output_stabilizers, strict=True)):
            if circuit.expectation(stabilizer, records, is_inverted) != (1, 0):
                raise ValueError(f"the measurements of the gadget do not determine stabilizer S{index} of its output")
        found = _expectations(circuit, columns[: len(paulis)], parities)
        for key, wanted in expected.items():
            value = found[key]
            if value not in (wanted, (-wanted[0], -wanted[1])):
                raise ValueError(f"the gadget has {_describe(key, value)}, but the ACTION has {_describe(key, wanted)}")
            if any(wanted):
                signs.add((key[0], value != wanted))
    for frame in range(1 << len(paulis)):
        if all(_parity(frame & logicals) == is_opposite for logicals, is_opposite in signs):
            return set(bits(frame))
    raise ValueError(
        "the gadget differs from the ACTION by more than a Pauli frame, or by one that depends on measurement outcomes"
    )
