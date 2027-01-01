"""Verify the ACTION of a ``@CLIFFORD_PROXY`` gadget on its native circuit.

The analysis of these rotations already finds what the gadget does without noise: its
output is a fixed logical Pauli times ``T|+>``, whatever the measurement outcomes are,
a readout that depends on the rotations is certain, and the others are those of a
Clifford circuit. The same analysis of the ACTION gives the same kind of description,
or shows that the ACTION does something else. Two outputs then differ by a Pauli frame,
and the readouts agree if the same parities of them are certain, with the same values.
"""

from collections.abc import Mapping, Sequence
from functools import reduce
from operator import xor

from deqagram import (
    CodeDefinition,
    GadgetDefinition,
    GadgetStatement,
    Instruction,
    PauliTarget,
    PreselectStatement,
    QubitTarget,
    ReadoutStatement,
)

from deq.circuit.parser import parse
from deq.transpiler.actions.validation import _action_gadget, _propagation_error
from deq.transpiler.circuits.gauss_sum import bits
from deq.transpiler.circuits.lowering import flatten_body
from deq.transpiler.circuits.metadata import ANNOTATION_INSTRUCTIONS, NOISE_INSTRUCTIONS_ALL
from deq.transpiler.clifford_proxy import CliffordProxyAnalysis, _null_space, _Outcome, analyze_native_body
from deq.transpiler.jit_noise_builder import ResolvedPropagation
from deq.transpiler.jit_transpiler import Check

LOGICAL_QUBIT = next(
    definition
    for definition in parse("CODE Logical [[1,1,1]] { LOGICAL X0 Z0 }").definitions
    if isinstance(definition, CodeDefinition)
)
"""The code of an output of an ACTION, which consists of bare logical qubits."""
RESETS = frozenset({"R", "RX", "RY", "RZ"})


def _require_resets(statements: Sequence[GadgetStatement], owner: str) -> None:
    """Raise unless every qubit is reset before its first use, as nothing tells which state it has."""
    prepared: set[int] = set()
    for statement in statements:
        if not isinstance(statement, Instruction):
            continue
        name = statement.name.upper()
        if name in NOISE_INSTRUCTIONS_ALL or name in ANNOTATION_INSTRUCTIONS or name == "MPAD":
            continue
        qubits = {target.index for target in statement.targets if isinstance(target, (QubitTarget, PauliTarget))}
        if name in RESETS:
            prepared |= qubits
        if unprepared := sorted(qubits - prepared):
            raise ValueError(f"qubit {unprepared[0]} of the {owner} is used before it is reset by {', '.join(sorted(RESETS))}")


def _compare_readouts(
    gadget: CliffordProxyAnalysis, action: CliffordProxyAnalysis, readouts: Sequence[Check]
) -> None:
    """Raise unless the same parities of ``readouts`` and of the ACTION's measurements are certain and equal."""
    found = [gadget.native_readout(index, members) for index, (members, _) in enumerate(readouts)]
    wanted = [action.native_readout(index, {index}) for index in range(len(readouts))]

    def parity(outcomes: Sequence[_Outcome], selected: Sequence[int], is_flipped: bool) -> str:
        total = reduce(xor, (outcomes[index] for index in selected))
        return "random" if total.branches else str(int(total.parity ^ is_flipped))

    for outcomes in (found, wanted):
        branches = [list(bits(outcome.branches)) for outcome in outcomes]
        width = sum(outcome.branches.bit_length() for outcome in outcomes)
        for selected in _null_space(branches, width):
            is_flipped = reduce(xor, (readouts[index][1] for index in selected))
            values = parity(found, selected, is_flipped), parity(wanted, selected, False)
            if values[0] != values[1]:
                names = " ".join(f"#{index}" for index in selected)
                raise ValueError(f"the parity of READOUT {names} is {values[0]}, but it is {values[1]} in the ACTION")


def verify_native_action(
    gadget: GadgetDefinition,
    codes: dict[str, CodeDefinition],
    analysis: CliffordProxyAnalysis,
    readouts: Sequence[Check],
    unfinished_checks: Sequence[Check],
    propagations: Mapping[int, ResolvedPropagation],
) -> set[int]:
    """Return the Pauli frame in which the native circuit of ``gadget`` implements its ACTION.

    The frame is the set of flipped logical columns of the output. ``readouts`` are the measurements of each READOUT
    and whether it has FLIP. ``propagations`` are the PROPAGATE statements by logical column, which have to declare
    this frame. Raises ``ValueError`` if there is none.
    """
    try:
        return _verify(gadget, codes, analysis, readouts, unfinished_checks, propagations)
    except ValueError as error:
        message = str(error)
        for name in (gadget.name, f"{gadget.name} ACTION"):
            message = message.removeprefix(f"GADGET {name!r}: ")
        raise ValueError(f"GADGET {gadget.name!r} ACTION: {message}") from error


def _verify(
    gadget: GadgetDefinition,
    codes: dict[str, CodeDefinition],
    analysis: CliffordProxyAnalysis,
    readouts: Sequence[Check],
    unfinished_checks: Sequence[Check],
    propagations: Mapping[int, ResolvedPropagation],
) -> set[int]:
    action = _action_gadget(gadget, codes)
    body = flatten_body(gadget.body)
    for statement in body:
        if isinstance(statement, PreselectStatement) or (isinstance(statement, ReadoutStatement) and statement.auto):
            raise ValueError("PRESELECT and READOUT AUTO are not supported with @CLIFFORD_PROXY")
    if any(propagation.statement.terms for propagation in propagations.values()):
        raise _propagation_error("@CLIFFORD_PROXY needs PROPAGATE rows without terms", propagations)

    action_body = flatten_body(action.body)
    _require_resets(action_body, "ACTION")
    ideal = analyze_native_body(action, {port.code_name: LOGICAL_QUBIT for port in action.output_ports}, action_body)
    if ideal.record_count != len(readouts):
        raise ValueError(f"the ACTION has {ideal.record_count} measurements, but the gadget has {len(readouts)} readouts")

    views = [analysis]
    simulated_body = flatten_body(gadget.body, for_simulate=True)
    _require_resets(body, "gadget")
    if simulated_body != body:
        _require_resets(simulated_body, "gadget")
        views.append(analyze_native_body(gadget, codes, simulated_body))
    frames = []
    for view in views:
        _compare_readouts(view, ideal, readouts)
        if view.native_checks(unfinished_checks) != list(unfinished_checks):
            raise ValueError("the simulated and the decoded view have different stabilizers of the output")
        frames.append((view.noiseless_output_frame or set()) ^ (ideal.noiseless_output_frame or set()))
    frame = frames[0]
    if any(other != frame for other in frames):
        raise ValueError("the simulated and the decoded view have different Pauli frames")
    if any((column in frame) != propagation.flip for column, propagation in propagations.items()):
        raise _propagation_error("the gadget has another Pauli frame relative to the ACTION", propagations)
    return frame
