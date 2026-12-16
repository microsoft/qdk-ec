"""Reusable gate-level mechanics for physical loss models."""

from __future__ import annotations

from deq.transpiler.loss.api import (
    GateLossPolicy,
    LossAnalysisState,
    LossGate,
    UnsupportedLossModelError,
)


def _has_lost_operand(gate: LossGate, state: LossAnalysisState) -> bool:
    return any(state.active_event_ids(qubit) for qubit in gate.qubits)


# The Pauli each controlled-Pauli gate applies to each operand's partner when
# that operand is in an eigenstate of it: Z for a control, the target Pauli for
# a target.
_CONTROLLED_PAULI_LOCAL_AXES = {
    "CZ": ("Z", "Z"),
    "CX": ("Z", "X"),
    "CY": ("Z", "Y"),
}


def handle_loss_source(event_id: int, state: LossAnalysisState) -> None:
    """Model the reset accompanying physical loss as a full Pauli envelope."""

    state.add_source_pauli_insertion(event_id)


def handle_measurement(gate: LossGate, state: LossAnalysisState) -> None:
    """Record a loss herald and the unresolved value of a lost measurement.

    The nominal measurement leaves the re-randomized lost qubit in a Z
    eigenstate, which later skipped couplings must account for.
    """

    if len(gate.qubits) != 1 or gate.measurement_index is None:
        raise UnsupportedLossModelError(
            f"M at body index {gate.body_index} requires one qubit and result"
        )
    qubit = gate.qubits[0]
    state.add_continuation_pauli_insertion(qubit, gate.boundary_before)
    state.record_loss_measurement(qubit, gate.measurement_index)
    state.apply_skip_entangling_axis(qubit, "Z", gate.boundary_after)


def handle_reset(gate: LossGate, state: LossAnalysisState) -> None:
    """Reload every reset qubit, terminating its active loss branches."""

    for qubit in gate.qubits:
        state.clear_loss(qubit)


def handle_skip(gate: LossGate, state: LossAnalysisState) -> None:
    """Apply the exact SKIP envelope rules supported by the loss graph.

    A skipped controlled-Pauli gate leaves its surviving partner unchanged
    when the lost operand is an eigenstate of the gate's local Pauli on it.
    The envelope therefore tracks that axis per loss branch and re-randomizes
    the lost qubit only before a coupling along a different axis.
    """

    if gate.control_measurement_index is not None:
        controlled_pauli = {"CX": "X", "CY": "Y", "CZ": "Z"}.get(gate.name)
        if controlled_pauli is None or len(gate.qubits) != 1:
            raise UnsupportedLossModelError(
                f"classically controlled {gate.source_name} is not supported"
            )
        state.add_loss_controlled_pauli_insertion(
            gate.control_measurement_index,
            gate.qubits[0],
            gate.boundary_after,
            (controlled_pauli,),
        )
        # On a lost target, the nominal Pauli flips the tracked axis's sign
        # whenever the record reads 1, so its sign is no longer known.
        state.add_continuation_pauli_insertion(gate.qubits[0], gate.boundary_after)
        return

    if not _has_lost_operand(gate, state):
        return
    if len(gate.qubits) == 1:
        state.conjugate_skip_axis(gate.qubits[0], gate.name)
        return
    local_axes = _CONTROLLED_PAULI_LOCAL_AXES.get(gate.name)
    if local_axes is None:
        raise UnsupportedLossModelError(
            f"exact SKIP envelope for gate {gate.source_name} is not implemented"
        )
    for qubit, axis in zip(gate.qubits, local_axes):
        state.apply_skip_entangling_axis(qubit, axis, gate.boundary_before)


def handle_propagate(gate: LossGate, state: LossAnalysisState) -> None:
    """Propagate each event with a lost operand to every gate operand.

    The nominal gate still acts on an operand that was already lost. For a
    controlled-Pauli gate that operand is tracked as a coupling along its local
    axis, so the gate cannot entangle it; any other gate re-randomizes it.
    """

    active_sources: dict[int, int] = {}
    for qubit in gate.qubits:
        for event_id in state.active_event_ids(qubit):
            active_sources.setdefault(event_id, qubit)
    local_axes = _CONTROLLED_PAULI_LOCAL_AXES.get(gate.name)
    for position, qubit in enumerate(gate.qubits):
        if local_axes is None:
            state.add_continuation_pauli_insertion(qubit, gate.boundary_after)
        else:
            state.apply_skip_entangling_axis(
                qubit, local_axes[position], gate.boundary_before
            )
    for event_id, lost_qubit in active_sources.items():
        for new_qubit in gate.qubits:
            state.propagate_loss(
                event_id,
                lost_qubit=lost_qubit,
                new_qubit=new_qubit,
                boundary=gate.boundary_after,
            )


def handle_apply_anyway_swap(gate: LossGate, state: LossAnalysisState) -> None:
    """Apply a physical SWAP by relocating each event's loss flag."""

    if gate.name != "SWAP":
        raise UnsupportedLossModelError(
            f"QDK APPLY_ANYWAY is supported only for SWAP, not {gate.source_name}"
        )
    first, second = gate.qubits
    event_ids = set(state.active_event_ids(first)) | set(state.active_event_ids(second))
    for event_id in event_ids:
        state.swap_losses(event_id, first, second, gate.boundary_after)


def handle_degrade(gate: LossGate, state: LossAnalysisState) -> None:
    """Reject DEGRADE until conditional survivor unitaries are represented exactly."""

    if not _has_lost_operand(gate, state):
        return
    raise UnsupportedLossModelError(
        f"exact DEGRADE envelope for gate {gate.source_name} is not implemented"
    )


def handle_residual_s_dagger(gate: LossGate, state: LossAnalysisState) -> None:
    """Add the ``{I, Z}`` Pauli envelope of S-dagger to each survivor.

    This describes one CZ compilation, so each lost operand is tracked as a
    skipped coupling along Z.
    """

    if not _has_lost_operand(gate, state):
        return
    active_sources: dict[int, int] = {}
    for qubit in gate.qubits:
        for event_id in state.active_event_ids(qubit):
            active_sources.setdefault(event_id, qubit)
        state.apply_skip_entangling_axis(qubit, "Z", gate.boundary_before)
    for event_id, branch_qubit in active_sources.items():
        for qubit in gate.qubits:
            if not state.event_has_active_loss(event_id, qubit):
                state.add_event_continuation_pauli_insertion(
                    event_id,
                    branch_qubit=branch_qubit,
                    qubit=qubit,
                    boundary=gate.boundary_after,
                    generators=("Z",),
                )


def handle_gate_policy(
    policy: GateLossPolicy, gate: LossGate, state: LossAnalysisState
) -> None:
    """Apply one QDK gate policy through the exact loss-analysis helpers."""

    # QDK reads a Loss record as false, so its conditional Pauli is skipped.
    if gate.control_measurement_index is not None:
        handle_skip(gate, state)
        return
    handlers = {
        GateLossPolicy.SKIP: handle_skip,
        GateLossPolicy.PROPAGATE: handle_propagate,
        GateLossPolicy.DEGRADE: handle_degrade,
        GateLossPolicy.RESIDUAL_S_DAGGER: handle_residual_s_dagger,
        GateLossPolicy.APPLY_ANYWAY: handle_apply_anyway_swap,
    }
    handlers[policy](gate, state)
