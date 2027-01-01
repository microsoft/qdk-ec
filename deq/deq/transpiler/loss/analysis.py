"""Whole-gadget traversal and individual-gate dispatch for loss models."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field

from deqagram import (
    CombinerTarget,
    GadgetDefinition,
    Instruction,
    LossTarget,
    MeasurementRecordTarget,
    PauliTarget,
    QubitTarget,
    Target,
)
from deq.transpiler.circuits.lowering import build_decomposed_body, flatten_body
from deq.transpiler.loss.api import (
    LossAnalysisState,
    LossGate,
    LossModel,
    UnsupportedLossModelError,
)
from deq.transpiler.loss.loss_graph import (
    LossBranch,
    LossEvent,
    LossEventGraph,
    PauliInsertion,
    build_loss_event_graph,
)
from deq.transpiler.circuits.metadata import (
    ANNOTATION_INSTRUCTIONS,
    CORRELATED_ERROR_INSTRUCTIONS,
    CorrelatedErrorChain,
    NOISE_INSTRUCTIONS_ALL,
    NON_CLIFFORD_INSTRUCTIONS,
    NON_CLIFFORD_ONE_QUBIT_GATES,
    NON_CLIFFORD_TWO_QUBIT_GATES,
    NON_CLIFFORD_PRODUCT_GATES,
    non_clifford_pauli_products,
    instruction_num_measurements,
)
from deq.transpiler.circuits.gates import (
    GateData,
    decompose_instruction,
    gate_data,
    split_pauli_targets,
)


@dataclass(frozen=True)
class LossAnalysisResult:
    """Loss graph plus physical-qubit mappings at the gadget boundary."""

    graph: LossEventGraph
    exit_qubits_by_event: dict[int, tuple[int, ...]]
    input_event_id_by_qubit: dict[int, int]


# Every single-qubit Clifford that a SKIP-lost qubit can absorb, keyed by
# canonical gate name, with the signed images of X, Y and Z under conjugation.
# Conjugating the lost qubit's stabilizing Pauli keeps its sign, which matters:
# a skipped controlled-Pauli gate is trivial only when the lost qubit is the +1
# eigenstate of its local Pauli.
_SINGLE_QUBIT_CLIFFORDS: dict[str, tuple[str, str, str]] = {
    "C_NXYZ": ("-Y", "+Z", "-X"),
    "C_NZYX": ("-Z", "+X", "-Y"),
    "C_XNYZ": ("-Y", "-Z", "+X"),
    "C_XYNZ": ("+Y", "-Z", "-X"),
    "C_XYZ": ("+Y", "+Z", "+X"),
    "C_ZNYX": ("+Z", "-X", "-Y"),
    "C_ZYNX": ("-Z", "-X", "+Y"),
    "C_ZYX": ("+Z", "+X", "+Y"),
    "H": ("+Z", "-Y", "+X"),
    "H_NXY": ("-Y", "-X", "-Z"),
    "H_NXZ": ("-Z", "-Y", "-X"),
    "H_NYZ": ("-X", "-Z", "-Y"),
    "H_XY": ("+Y", "+X", "-Z"),
    "H_YZ": ("-X", "+Z", "+Y"),
    "I": ("+X", "+Y", "+Z"),
    "S": ("+Y", "-X", "+Z"),
    "SQRT_X": ("+X", "+Z", "-Y"),
    "SQRT_X_DAG": ("+X", "-Z", "+Y"),
    "SQRT_Y": ("-Z", "+Y", "+X"),
    "SQRT_Y_DAG": ("+Z", "+Y", "-X"),
    "S_DAG": ("-Y", "+X", "+Z"),
    "X": ("+X", "-Y", "-Z"),
    "Y": ("-X", "+Y", "-Z"),
    "Z": ("-X", "-Y", "+Z"),
}


def _conjugate_axis(images: tuple[str, str, str], axis: str) -> str:
    """Conjugate a signed one-qubit Pauli such as ``"-X"`` by a Clifford's ``images``."""
    image = images["XYZ".index(axis[1])]
    if axis[0] == "+":
        return image
    return ("-" if image[0] == "+" else "+") + image[1]


@dataclass(frozen=True)
class _SkipAxisState:
    """SKIP envelope state of one lost qubit since its last re-randomization.

    ``axis`` is the signed one-qubit Pauli, such as ``"+X"``, whose +1
    eigenstate the lost qubit is taken to be, or ``None`` while it is fully random.
    ``predecessors`` holds the axes of earlier linked losses that do not share
    this branch's source Paulis, until the next coupling settles them.
    """

    axis: str | None = None
    predecessors: tuple[tuple[_PendingLossBranch, str], ...] = ()


@dataclass
class _PendingLossBranch:
    qubit: int
    loss_boundary: int
    loss_measurements: set[int] = field(default_factory=set)
    continuation_pauli_insertions: set[PauliInsertion] = field(default_factory=set)
    active: bool = True
    successor_event_id: int | None = None
    skip: _SkipAxisState = _SkipAxisState()

    def finish(self) -> LossBranch:
        return LossBranch(
            qubit=self.qubit,
            loss_boundary=self.loss_boundary,
            loss_measurements=tuple(self.loss_measurements),
            continuation_pauli_insertions=tuple(self.continuation_pauli_insertions),
            successor_event_id=self.successor_event_id,
        )


@dataclass
class _PendingLossEvent:
    event_id: int
    body_index: int
    target_index: int
    source_qubits: tuple[int, ...]
    loss_probability: float
    source_boundary: int
    branches: list[_PendingLossBranch]
    source_pauli_insertions: set[PauliInsertion] = field(default_factory=set)
    companion_pauli_insertions: set[PauliInsertion] = field(default_factory=set)

    def finish(self) -> LossEvent:
        return LossEvent(
            event_id=self.event_id,
            body_index=self.body_index,
            target_index=self.target_index,
            source_qubits=self.source_qubits,
            loss_probability=self.loss_probability,
            source_boundary=self.source_boundary,
            branches=tuple(branch.finish() for branch in self.branches),
            source_pauli_insertions=tuple(self.source_pauli_insertions),
            companion_pauli_insertions=frozenset(self.companion_pauli_insertions),
        )


class _MutableLossAnalysisState(LossAnalysisState):
    def __init__(self) -> None:
        self.events: dict[int, _PendingLossEvent] = {}
        self.pending: dict[int, list[tuple[_PendingLossEvent, _PendingLossBranch]]] = (
            defaultdict(list)
        )

    def add_source_event(
        self,
        *,
        event_id: int,
        body_index: int,
        target_index: int,
        source_qubits: tuple[int, ...],
        probability: float,
        boundary: int,
    ) -> None:
        predecessors: tuple[tuple[_PendingLossBranch, str], ...] = ()
        if len(source_qubits) == 1:
            (qubit,) = source_qubits
            predecessors = self._link_prior_losses_to_new_source(qubit, event_id)
        branches = [
            _PendingLossBranch(
                qubit=qubit,
                loss_boundary=boundary,
                skip=_SkipAxisState(predecessors=predecessors),
            )
            for qubit in source_qubits
        ]
        event = _PendingLossEvent(
            event_id=event_id,
            body_index=body_index,
            target_index=target_index,
            source_qubits=source_qubits,
            loss_probability=probability,
            source_boundary=boundary,
            branches=branches,
        )
        self.events[event_id] = event
        for branch in branches:
            self.pending[branch.qubit].append((event, branch))

    def _link_prior_losses_to_new_source(
        self, qubit: int, successor_event_id: int
    ) -> tuple[tuple[_PendingLossBranch, str], ...]:
        """Share suffixes only between single-source events on this branch.

        Successor links include the whole event, so linking joint sources can
        introduce loss effects from another source qubit. The successor's
        source Paulis are not shared, so each predecessor already committed to
        a SKIP axis is returned with that axis: a later coupling along another
        axis must re-randomize the predecessor without touching the successor.
        """

        retained: list[tuple[_PendingLossEvent, _PendingLossBranch]] = []
        predecessors: list[tuple[_PendingLossBranch, str]] = []
        for event, branch in self.pending.get(qubit, ()):
            if branch.active and len(event.source_qubits) == 1:
                branch.active = False
                branch.successor_event_id = successor_event_id
                if branch.skip.axis is not None:
                    predecessors.append((branch, branch.skip.axis))
                predecessors.extend(branch.skip.predecessors)
            else:
                retained.append((event, branch))
        # Linked branches continue through the successor instead of pending here.
        if retained:
            self.pending[qubit] = retained
        else:
            self.pending.pop(qubit, None)
        return tuple(predecessors)

    def active_event_ids(self, qubit: int) -> tuple[int, ...]:
        return tuple(
            sorted({event.event_id for event, _ in self.pending.get(qubit, ())})
        )

    def event_has_active_loss(self, event_id: int, qubit: int) -> bool:
        return any(
            event.event_id == event_id for event, _ in self.pending.get(qubit, ())
        )

    def add_continuation_pauli_insertion(
        self,
        qubit: int,
        boundary: int,
        generators: tuple[str, ...] = ("X", "Z"),
    ) -> None:
        insertion = PauliInsertion(
            boundary=boundary,
            qubit=qubit,
            generators=generators,
        )
        randomizes_qubit = insertion.generators == ("X", "Z")
        for _, branch in self.pending.get(qubit, ()):
            branch.continuation_pauli_insertions.add(insertion)
            if randomizes_qubit:
                branch.skip = _SkipAxisState()

    # This is the event-specific form of the broadcast operation above.
    def add_event_continuation_pauli_insertion(
        self,
        event_id: int,
        *,
        branch_qubit: int,
        qubit: int,
        boundary: int,
        generators: tuple[str, ...] = ("X", "Z"),
    ) -> None:
        for event, branch in self.pending.get(branch_qubit, ()):
            if event.event_id == event_id:
                branch.continuation_pauli_insertions.add(
                    PauliInsertion(
                        boundary=boundary,
                        qubit=qubit,
                        generators=generators,
                    )
                )
                return
        raise ValueError(
            f"event {event_id} has no active loss branch on qubit {branch_qubit}"
        )

    def add_source_pauli_insertion(
        self,
        event_id: int,
        generators: tuple[str, ...] = ("X", "Z"),
    ) -> None:
        event = self.events[event_id]
        for qubit in event.source_qubits:
            event.source_pauli_insertions.add(
                PauliInsertion(
                    boundary=event.source_boundary,
                    qubit=qubit,
                    generators=generators,
                )
            )

    def add_loss_controlled_pauli_insertion(
        self,
        measurement_index: int,
        qubit: int,
        boundary: int,
        generators: tuple[str, ...],
    ) -> None:
        for event in self.events.values():
            if self.event_has_active_loss(event.event_id, qubit):
                continue
            for branch in event.branches:
                if measurement_index in branch.loss_measurements:
                    branch.continuation_pauli_insertions.add(
                        PauliInsertion(boundary, qubit, generators)
                    )

    def record_loss_measurement(self, qubit: int, measurement_index: int) -> None:
        for _, branch in self.pending.get(qubit, ()):
            branch.loss_measurements.add(measurement_index)

    def clear_loss(self, qubit: int) -> None:
        for _, branch in self.pending.pop(qubit, ()):
            branch.active = False

    def _add_active_branch(
        self,
        event: _PendingLossEvent,
        qubit: int,
        boundary: int,
        *,
        add_continuation_insertion: bool,
    ) -> None:
        """Add one active physical branch unless the event already occupies it."""

        if self.event_has_active_loss(event.event_id, qubit):
            return
        branch = self._new_branch(event, qubit, boundary)
        if add_continuation_insertion:
            branch.continuation_pauli_insertions.add(
                PauliInsertion(boundary=boundary, qubit=qubit)
            )

    def _new_branch(
        self, event: _PendingLossEvent, qubit: int, boundary: int
    ) -> _PendingLossBranch:
        branch = _PendingLossBranch(qubit=qubit, loss_boundary=boundary)
        event.branches.append(branch)
        self.pending[qubit].append((event, branch))
        return branch

    def propagate_loss(
        self,
        event_id: int,
        *,
        lost_qubit: int,
        new_qubit: int,
        boundary: int,
    ) -> None:
        if not self.event_has_active_loss(event_id, lost_qubit):
            raise ValueError(
                f"event {event_id} has no active loss branch on qubit {lost_qubit}"
            )
        self._add_active_branch(
            self.events[event_id],
            new_qubit,
            boundary,
            add_continuation_insertion=True,
        )

    def swap_losses(
        self, event_id: int, first_qubit: int, second_qubit: int, boundary: int
    ) -> None:
        event = self.events[event_id]
        first_lost = self.event_has_active_loss(event_id, first_qubit)
        second_lost = self.event_has_active_loss(event_id, second_qubit)
        if first_lost and second_lost:
            first = self._event_branch(event_id, first_qubit)
            second = self._event_branch(event_id, second_qubit)
            first.skip, second.skip = second.skip, first.skip
            return
        if not first_lost and not second_lost:
            return
        source = first_qubit if first_lost else second_qubit
        destination = second_qubit if first_lost else first_qubit
        moved = self._event_branch(event_id, source)
        moved.active = False
        retained = [entry for entry in self.pending[source] if entry[1].active]
        if retained:
            self.pending[source] = retained
        else:
            self.pending.pop(source, None)
        self._new_branch(event, destination, boundary).skip = moved.skip

    def _event_branch(self, event_id: int, qubit: int) -> _PendingLossBranch:
        return next(
            branch
            for event, branch in self.pending[qubit]
            if event.event_id == event_id
        )

    def conjugate_skip_axis(self, qubit: int, gate_name: str) -> None:
        clifford = _SINGLE_QUBIT_CLIFFORDS.get(gate_name)
        if clifford is None:
            raise UnsupportedLossModelError(
                f"exact SKIP envelope for single-qubit gate {gate_name} is not implemented"
            )
        for _, branch in self.pending.get(qubit, ()):
            axis = branch.skip.axis
            branch.skip = _SkipAxisState(
                axis=None if axis is None else _conjugate_axis(clifford, axis),
                predecessors=tuple(
                    (predecessor, _conjugate_axis(clifford, predecessor_axis))
                    for predecessor, predecessor_axis in branch.skip.predecessors
                ),
            )

    def apply_skip_entangling_axis(
        self, qubit: int, axis: str, boundary: int
    ) -> None:
        if axis not in {"X", "Y", "Z"}:
            raise ValueError(f"unsupported SKIP axis {axis!r}")
        coupling_axis = f"+{axis}"
        insertion = PauliInsertion(boundary=boundary, qubit=qubit)
        for _, branch in self.pending.get(qubit, ()):
            tracked_axis = branch.skip.axis
            if tracked_axis is not None and tracked_axis != coupling_axis:
                branch.continuation_pauli_insertions.add(insertion)
            for predecessor, predecessor_axis in branch.skip.predecessors:
                if predecessor_axis != coupling_axis:
                    predecessor.continuation_pauli_insertions.add(insertion)
            branch.skip = _SkipAxisState(axis=coupling_axis)

    def finish(self, measurement_count: int) -> LossEventGraph:
        return build_loss_event_graph(
            (event.finish() for event in self.events.values()),
            measurement_count=measurement_count,
        )


@dataclass(frozen=True)
class _LossSource:
    body_index: int
    target_index: int
    probability: float
    qubits: tuple[int, ...]
    paulis: tuple[PauliTarget, ...] = ()


def _collect_loss_sources(body: Sequence[object]) -> list[_LossSource]:
    sources = []
    chain = CorrelatedErrorChain()
    for body_index, statement in enumerate(body):
        remaining = chain.advance(statement)
        if not isinstance(statement, Instruction):
            continue
        name = statement.name.upper()
        if name in CORRELATED_ERROR_INSTRUCTIONS:
            probability = remaining * float(statement.arguments[0])
            losses = [target for target in statement.targets if isinstance(target, LossTarget)]
            if not losses:
                continue
            if any(not isinstance(target, (LossTarget, PauliTarget)) for target in statement.targets):
                raise ValueError(f"{name} requires Pauli or loss targets")
            qubits = tuple(target.index for target in losses)
            if len(set(qubits)) != len(qubits):
                raise ValueError(f"{name} contains a duplicate loss target")
            if probability:
                sources.append(_LossSource(
                    body_index, 0, probability, qubits,
                    tuple(target for target in statement.targets if isinstance(target, PauliTarget)),
                ))
            continue
        if any(isinstance(target, LossTarget) for target in statement.targets):
            raise ValueError("L targets are only supported by correlated-error instructions")
        if name != "LOSS_ERROR":
            continue
        if len(statement.arguments) != 1:
            raise ValueError(
                f"LOSS_ERROR at flattened body index {body_index} requires "
                "exactly one probability"
            )
        probability = float(statement.arguments[0])
        if not 0.0 <= probability <= 1.0:
            raise ValueError(
                f"LOSS_ERROR probability at flattened body index {body_index} "
                f"must be in [0, 1], got {probability}"
            )
        targets = [
            (target_index, target)
            for target_index, target in enumerate(statement.targets)
            if isinstance(target, QubitTarget)
        ]
        if len(targets) != len(statement.targets):
            raise ValueError(
                f"LOSS_ERROR at flattened body index {body_index} accepts "
                "only qubit targets"
            )
        if not targets:
            raise ValueError(
                f"LOSS_ERROR at flattened body index {body_index} requires at "
                "least one qubit target"
            )
        qubits = [target.index for _, target in targets]
        if len(set(qubits)) != len(qubits):
            raise ValueError(
                f"LOSS_ERROR at flattened body index {body_index} contains a "
                "duplicate qubit target"
            )
        for target_index, target in targets:
            if target.inverted:
                raise ValueError("LOSS_ERROR qubit targets cannot be inverted")
            if probability == 0.0:
                continue
            sources.append(_LossSource(body_index, target_index, probability, (target.index,)))
    return sources


def _split_source_occurrences(statement: Instruction) -> list[Instruction]:
    gate = gate_data(statement.name)
    assert isinstance(gate, GateData)
    if gate.name == "MPAD":
        return [
            Instruction(
                name=statement.name,
                arguments=statement.arguments,
                targets=[target],
            )
            for target in statement.targets
        ]
    if gate.takes_pauli_targets:
        occurrences = []
        for group in split_pauli_targets(
            statement.targets, instruction_name=statement.name
        ):
            targets: list[Target] = []
            for index, target in enumerate(group):
                if index:
                    targets.append(CombinerTarget())
                targets.append(target)
            occurrences.append(
                Instruction(
                    name=statement.name,
                    arguments=statement.arguments,
                    targets=targets,
                )
            )
        return occurrences

    targets = [
        target
        for target in statement.targets
        if isinstance(target, (QubitTarget, PauliTarget, MeasurementRecordTarget))
    ]
    if len(targets) != len(statement.targets):
        raise UnsupportedLossModelError(
            f"gate {statement.name} with non-qubit targets is not supported by "
            "loss-model analysis"
        )
    group_size = 2 if gate.is_two_qubit_gate else 1
    if len(targets) % group_size != 0:
        raise ValueError(
            f"{statement.name} requires target groups of size {group_size}"
        )
    occurrences = []
    for index in range(0, len(targets), group_size):
        group = targets[index : index + group_size]
        record_targets = [
            target for target in group if isinstance(target, MeasurementRecordTarget)
        ]
        if record_targets and not (
            group_size == 2
            and isinstance(group[0], MeasurementRecordTarget)
            and isinstance(group[1], QubitTarget)
        ):
            raise UnsupportedLossModelError(
                f"gate {statement.name} has an unsupported classical target group"
            )
        occurrences.append(
            Instruction(
            name=statement.name,
            arguments=statement.arguments,
                targets=group,
            )
        )
    return occurrences


def _loss_gate_from_source_occurrence(
    occurrence: Instruction,
    *,
    body_index: int,
    measurement_index: int | None,
    prior_measurement_count: int,
    boundary: int,
    boundary_after: int,
) -> LossGate:
    try:
        gate = gate_data(occurrence.name)
    except IndexError:
        raise UnsupportedLossModelError(
            f"unknown gate {occurrence.name} is not supported by Stim"
        ) from None
    assert isinstance(gate, GateData)
    control_measurement_indices = [
        prior_measurement_count - target.offset
        for target in occurrence.targets
        if isinstance(target, MeasurementRecordTarget)
    ]
    if len(control_measurement_indices) > 1:
        raise UnsupportedLossModelError(
            f"gate {occurrence.name} has multiple measurement-record controls"
        )
    if any(index < 0 for index in control_measurement_indices):
        raise ValueError(
            f"gate {occurrence.name} references a measurement before the gadget"
        )
    return LossGate(
        name=gate.name,
        source_name=occurrence.name.upper(),
        arguments=tuple(float(argument) for argument in occurrence.arguments),
        qubits=tuple(
            target.index
            for target in occurrence.targets
            if isinstance(target, (QubitTarget, PauliTarget))
        ),
        measurement_index=measurement_index,
        control_measurement_index=(
            control_measurement_indices[0] if control_measurement_indices else None
        ),
        body_index=body_index,
        boundary_before=boundary,
        boundary_after=boundary_after,
        produces_measurement=gate.produces_measurements,
        resets_qubits=gate.is_reset,
        is_source_gate=True,
    )


def _decompose_instruction_for_loss(
    statement: Instruction,
    *,
    body_index: int,
    measurement_indices: tuple[int, ...],
    measurement_index: int,
    boundary: int,
    span: int,
) -> list[LossGate]:
    decomposed = decompose_instruction(statement)
    gates: list[LossGate] = []
    measurement_cursor = 0
    instruction_offset = 0
    for instruction in decomposed:
        name = instruction.name
        if name == "TICK":
            continue
        if name == "I":
            continue
        boundary_before = boundary + instruction_offset
        instruction_offset += 1
        if name == "MPAD":
            measurement_cursor += instruction_num_measurements(str(instruction))
            continue
        if name not in {"H", "S", "CX", "M", "R"}:
            raise UnsupportedLossModelError(
                f"decomposition of {statement.name} produced unsupported "
                f"primitive {name}"
            )
        targets = instruction.targets_copy()
        group_size = 2 if name == "CX" else 1
        if len(targets) % group_size != 0:
            raise ValueError(
                f"decomposed {name} requires target groups of size {group_size}"
            )
        for index in range(0, len(targets), group_size):
            group = targets[index : index + group_size]
            control_measurement_index = None
            if group[0].is_measurement_record_target:
                if len(group) != 2 or not group[1].is_qubit_target:
                    raise UnsupportedLossModelError(
                        f"decomposition of {statement.name} contains an "
                        "unsupported classical target group"
                    )
                control_index = measurement_index + measurement_cursor + group[0].value
                if control_index < 0:
                    raise ValueError(
                        f"gate {statement.name} references a measurement before "
                        "the gadget"
                    )
                control_measurement_index = control_index
                qubits = (group[1].value,)
            else:
                if not all(target.is_qubit_target for target in group):
                    raise UnsupportedLossModelError(
                        f"decomposition of {statement.name} contains a non-qubit target"
                    )
                qubits = tuple(target.value for target in group)
            primitive_measurement_index = None
            if name == "M":
                if measurement_cursor >= len(measurement_indices):
                    raise ValueError(
                        f"decomposition of {statement.name} produced too many "
                        "measurements"
                    )
                primitive_measurement_index = measurement_indices[measurement_cursor]
                measurement_cursor += 1
            gates.append(
                LossGate(
                    name=name,
                    source_name=statement.name.upper(),
                    arguments=tuple(instruction.gate_args_copy()),
                    qubits=qubits,
                    measurement_index=primitive_measurement_index,
                    control_measurement_index=control_measurement_index,
                    body_index=body_index,
                    boundary_before=boundary_before,
                    boundary_after=boundary_before + 1,
                    produces_measurement=name == "M",
                    resets_qubits=name == "R",
                    is_source_gate=False,
                )
            )
    if instruction_offset != span:
        raise ValueError(
            f"decomposition of {statement.name} occupied {instruction_offset} "
            f"instructions, expected timeline span {span}"
        )
    if measurement_cursor != len(measurement_indices):
        raise ValueError(
            f"decomposition of {statement.name} produced {measurement_cursor} "
            f"measurements, expected {len(measurement_indices)}"
        )
    return gates


def _loss_gates_for_instruction(
    statement: Instruction,
    *,
    body_index: int,
    measurement_index: int,
    boundary: int,
    span: int,
    native_gates: frozenset[str],
) -> tuple[list[LossGate], int]:
    source_name = statement.name.upper()
    if source_name in NON_CLIFFORD_INSTRUCTIONS:
        if source_name in NON_CLIFFORD_ONE_QUBIT_GATES:
            return [], measurement_index
        if source_name in NON_CLIFFORD_PRODUCT_GATES:
            supports = [
                tuple(product.support)
                for product in non_clifford_pauli_products(statement)
            ]
        else:
            group_size = 2 if source_name in NON_CLIFFORD_TWO_QUBIT_GATES else 3
            supports = [
                tuple(target.index for target in statement.targets[offset:offset + group_size])
                for offset in range(0, len(statement.targets), group_size)
            ]
        return [
            LossGate(
                name=source_name, source_name=source_name,
                arguments=tuple(statement.arguments), qubits=support,
                measurement_index=None, control_measurement_index=None,
                body_index=body_index, boundary_before=boundary,
                boundary_after=boundary + span,
                produces_measurement=False, resets_qubits=False, is_source_gate=True,
            )
            for support in supports
        ], measurement_index
    try:
        source_gate = gate_data(source_name)
    except IndexError:
        raise UnsupportedLossModelError(
            f"unknown gate {statement.name} is not supported by Stim"
        ) from None
    assert isinstance(source_gate, GateData)
    statement_measurement_count = instruction_num_measurements(str(statement))
    if source_gate.name == "MPAD":
        return [], measurement_index + statement_measurement_count

    if source_gate.name not in native_gates:
        measurement_indices = tuple(
            range(
                measurement_index,
                measurement_index + statement_measurement_count,
            )
        )
        return (
            _decompose_instruction_for_loss(
                statement,
                body_index=body_index,
                measurement_indices=measurement_indices,
                measurement_index=measurement_index,
                boundary=boundary,
                span=span,
            ),
            measurement_index + statement_measurement_count,
        )

    gates: list[LossGate] = []
    for occurrence in _split_source_occurrences(statement):
        occurrence_measurement_count = instruction_num_measurements(str(occurrence))
        if occurrence_measurement_count > 1:
            raise ValueError(
                f"atomized {occurrence.name} produced "
                f"{occurrence_measurement_count} measurements"
            )
        prior_measurement_count = measurement_index
        occurrence_measurement_index = (
            measurement_index if occurrence_measurement_count else None
        )
        measurement_index += occurrence_measurement_count
        gates.append(
            _loss_gate_from_source_occurrence(
                occurrence,
                body_index=body_index,
                measurement_index=occurrence_measurement_index,
                prior_measurement_count=prior_measurement_count,
                boundary=boundary,
                boundary_after=boundary + span,
            )
        )
    return gates, measurement_index


def analyze_loss_events(
    gadget: GadgetDefinition,
    model: LossModel,
) -> LossAnalysisResult:
    """Traverse one gadget, returning its graph and physical boundary mappings.

    Each declared input qubit receives a synthetic source at boundary ``0``,
    modelling a loss that entered from an upstream gadget. Synthetic event IDs
    follow the gadget's own ``LOSS_ERROR`` event IDs.

    ``exit_qubits_by_event`` maps each event ID to the physical qubits that still
    carry an active loss branch once the body finishes -- the qubits on which the
    loss leaves the gadget. ``input_event_id_by_qubit`` maps each seeded input
    physical qubit to its event ID.
    """

    body = flatten_body(list(gadget.body))
    decomposed_body = build_decomposed_body(body)
    loss_sources = _collect_loss_sources(body)
    if not isinstance(model, LossModel):
        raise TypeError(
            f"{type(model).__name__} does not implement the LossModel protocol"
        )
    native_gates = frozenset(name.upper() for name in model.native_gates)
    total_measurements = sum(
        instruction_num_measurements(str(statement))
        for statement in body
        if isinstance(statement, Instruction)
    )

    input_qubits = [
        qubit for port in gadget.input_ports for qubit in port.qubit_indices
    ]
    input_event_id_by_qubit = {
        qubit: len(loss_sources) + offset
        for offset, qubit in enumerate(input_qubits)
    }

    if not loss_sources and not input_event_id_by_qubit:
        return LossAnalysisResult(
            graph=build_loss_event_graph((), measurement_count=total_measurements),
            exit_qubits_by_event={},
            input_event_id_by_qubit={},
        )

    sources_by_body_index: dict[int, list[tuple[int, _LossSource]]] = (
        defaultdict(list)
    )
    for event_id, source in enumerate(loss_sources):
        sources_by_body_index[source.body_index].append((event_id, source))

    state = _MutableLossAnalysisState()
    for qubit, event_id in input_event_id_by_qubit.items():
        state.add_source_event(
            event_id=event_id,
            body_index=0,
            target_index=0,
            source_qubits=(qubit,),
            probability=1.0,
            boundary=0,
        )
        model.handle_loss_source(event_id, state)
    measurement_index = 0
    for body_index, statement in enumerate(body):
        boundary = decomposed_body.body_start_at[body_index]
        for event_id, source in sources_by_body_index.get(
            body_index, ()
        ):
            state.add_source_event(
                event_id=event_id,
                body_index=body_index,
                target_index=source.target_index,
                source_qubits=source.qubits,
                probability=source.probability,
                boundary=boundary,
            )
            model.handle_loss_source(event_id, state)
            envelope_generators = {
                (insertion.boundary, insertion.qubit, generator)
                for insertion in state.events[event_id].source_pauli_insertions
                for generator in insertion.generators
            }
            for target in source.paulis:
                insertion = PauliInsertion(boundary, target.index, (target.pauli,))
                state.events[event_id].source_pauli_insertions.add(insertion)
                if (boundary, target.index, target.pauli) not in envelope_generators:
                    state.events[event_id].companion_pauli_insertions.add(insertion)

        if not isinstance(statement, Instruction):
            continue
        source_name = statement.name.upper()
        if (
            source_name in NOISE_INSTRUCTIONS_ALL
            or source_name in ANNOTATION_INSTRUCTIONS
        ):
            continue
        boundary_after = (
            decomposed_body.body_start_at[body_index + 1]
            if body_index + 1 < len(decomposed_body.body_start_at)
            else len(decomposed_body.instructions)
        )
        gates, measurement_index = _loss_gates_for_instruction(
            statement,
            body_index=body_index,
            measurement_index=measurement_index,
            boundary=boundary,
            span=boundary_after - boundary,
            native_gates=native_gates,
        )
        for gate in gates:
            if gate.name in NON_CLIFFORD_INSTRUCTIONS and gate.name not in native_gates:
                if len(gate.qubits) > 1 and any(state.active_event_ids(qubit) for qubit in gate.qubits):
                    raise UnsupportedLossModelError(
                        f"loss model does not define multi-qubit non-Clifford gate {gate.name}; "
                        "provide explicit LOSS metadata or a custom loss model with this native gate"
                    )
                continue
            model.handle_gate(gate, state)

    assert measurement_index == total_measurements
    # Qubits still carrying an active, *unheralded* loss branch when the body
    # ends are the qubits on which the loss leaves the gadget. A branch that was
    # measured (has loss_measurements) is resolved in-gadget and does not exit.
    exit_qubits_by_event: dict[int, set[int]] = defaultdict(set)
    for qubit, entries in state.pending.items():
        for event, branch in entries:
            if branch.active and not branch.loss_measurements:
                exit_qubits_by_event[event.event_id].add(qubit)
    exits = {
        event_id: tuple(sorted(qubits))
        for event_id, qubits in exit_qubits_by_event.items()
    }
    return LossAnalysisResult(
        graph=state.finish(measurement_count=measurement_index),
        exit_qubits_by_event=exits,
        input_event_id_by_qubit=input_event_id_by_qubit,
    )
