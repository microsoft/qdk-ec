"""Semantic validation of definition bodies, independent of the parser backend.

These checks operate on :mod:`deqagram` objects, so they live in one
place that any producer of those objects can call. They enforce deq's structural
rules that go beyond grammar: INPUT/OUTPUT port ordering, the requirement that
CONDITIONAL / PROPAGATE follow all OUTPUT ports, PRESELECT placement, and the
ban on ports inside REPEAT blocks.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any, Literal

from deqagram import (
    CheckStatement,
    CodeDefinition,
    ConditionalStatement,
    Decorator,
    Definition,
    ErrorStatement,
    GadgetApplication,
    GadgetDefinition,
    InputPort,
    Instruction,
    LossStatement,
    LossTarget,
    LogicalOperator,
    MeasurementRecordTarget,
    OutputPort,
    PauliProduct,
    PauliTarget,
    PhysicalMeasurementTarget,
    PreselectStatement,
    PropagateStatement,
    QubitTarget,
    ReadoutStatement,
    RepeatBlock,
    ProgramDefinition,
)
from deq.transpiler.circuits.metadata import (
    ANNOTATION_INSTRUCTIONS,
    instruction_num_measurements,
    validate_non_clifford_instruction,
)
from deq.circuit.metadata import METADATA_DECORATORS, metadata_from


def _at(item: Any) -> str:
    """Render a ``" (line N)"`` suffix for a statement that carries a location."""
    line = getattr(item, "source_line", None)
    return f" (line {line})" if line is not None else ""


def validate_repeat_body(body: list[Any]) -> None:
    """Raise SyntaxError if INPUT/OUTPUT ports appear inside a REPEAT block."""
    for item in body:
        match item:
            case InputPort():
                kind = "INPUT"
            case OutputPort():
                kind = "OUTPUT"
            case _:
                continue
        raise SyntaxError(f"{kind} port cannot appear inside a REPEAT block{_at(item)}")


def validate_conditional_after_output(body: list[Any], gadget_name: str) -> None:
    """Raise SyntaxError if any CONDITIONAL appears before the last OUTPUT."""
    last_output = -1
    first_conditional = len(body)
    for i, item in enumerate(body):
        match item:
            case OutputPort():
                last_output = i
            case ConditionalStatement() if i < first_conditional:
                first_conditional = i
    if first_conditional < last_output:
        raise SyntaxError(
            f"CONDITIONAL must appear after all OUTPUT statements in "
            f"GADGET {gadget_name!r}{_at(body[first_conditional])}; the logical "
            f"correction is applied at the end of the gadget, not mid-circuit"
        )


def validate_propagate_after_output(body: list[Any], gadget_name: str) -> None:
    """Raise SyntaxError if any PROPAGATE appears before the last OUTPUT."""
    last_output = -1
    first_propagate = len(body)
    for i, item in enumerate(body):
        match item:
            case OutputPort():
                last_output = i
            case PropagateStatement() if i < first_propagate:
                first_propagate = i
    if first_propagate < last_output:
        raise SyntaxError(
            f"PROPAGATE must appear after all OUTPUT statements in "
            f"GADGET {gadget_name!r}{_at(body[first_propagate])}; it pins one "
            f"row of the output correction propagation, which is meaningful "
            f"only after the OUTPUT layout is fixed"
        )


def _walk_preselect_aware(body: list[Any]) -> Any:
    """Yield (kind, item) tuples for preselect validation.

    ``kind`` is one of: 'instruction', 'preselect',
    'repeat_enter', 'repeat_exit'.
    """
    for item in body:
        match item:
            case RepeatBlock():
                yield ("repeat_enter", item)
                for sub in item.body:
                    yield from _walk_preselect_aware([sub])
                yield ("repeat_exit", item)
            case Instruction():
                yield ("instruction", item)
            case PreselectStatement():
                yield ("preselect", item)


def is_private(decorators: Sequence[Decorator]) -> bool:
    """Validate and recognize the definition-only, argument-free PRIVATE marker."""
    private = [decorator for decorator in decorators if decorator.name == "PRIVATE"]
    if len(private) > 1:
        raise SyntaxError("@PRIVATE may only appear once per definition")
    if private and private[0].arguments:
        raise SyntaxError("@PRIVATE takes no arguments")
    return bool(private)


def _validate_clifford_proxy(definition: Definition) -> None:
    """Accept ``@CLIFFORD_PROXY`` only before a GADGET, and without arguments."""
    for decorator in definition.decorators:
        if decorator.name == "CLIFFORD_PROXY":
            if not isinstance(definition, GadgetDefinition):
                kind = type(definition).__name__.removesuffix("Definition").upper()
                raise SyntaxError(f"@CLIFFORD_PROXY marks a GADGET, not {kind} {definition.name!r}")
            if decorator.arguments:
                raise SyntaxError("@CLIFFORD_PROXY takes no arguments")

    def reject(body: Sequence[Any]) -> None:
        for item in body:
            if any(decorator.name == "CLIFFORD_PROXY" for decorator in getattr(item, "decorators", ())):
                hint = f"; write it once before the gadget: @CLIFFORD_PROXY GADGET {definition.name} {{ ... }}"
                raise SyntaxError(
                    f"@CLIFFORD_PROXY marks a whole gadget, not a statement{_at(item)}"
                    + (hint if isinstance(definition, GadgetDefinition) else "")
                )
            if isinstance(item, RepeatBlock):
                reject(item.body)

    if not isinstance(definition, CodeDefinition):
        reject(definition.body)


def validate_preselect(
    body: list[Any], gadget_name: str, *, check_input_isolation: bool = True
) -> None:
    """Validate PRESELECT placement and data-qubit isolation.

    Rules enforced:
    1. PRESELECT cannot appear inside a REPEAT block.
    2. rec[-k] must reference an existing measurement.
    3. No instruction before the last PRESELECT may touch any qubit
       declared in an INPUT port — this ensures the retry region
       (gadget start → last PRESELECT) is isolated from data qubits
       and safe to re-execute.

    Private definitions defer rule 3 to their expanded public compositions
    by passing ``check_input_isolation=False``; rules 1 and 2 still apply.
    """
    # Collect INPUT qubit indices.
    input_qubits: set[int] = set()
    for item in body:
        if isinstance(item, InputPort):
            input_qubits.update(item.qubit_indices)

    # First pass: validate placement and collect the position of the
    # last PRESELECT in the flat walk order.
    cum_measurements = 0
    repeat_depth = 0
    has_preselect = False
    for kind, item in _walk_preselect_aware(body):
        if kind == "repeat_enter":
            repeat_depth += 1
        elif kind == "repeat_exit":
            repeat_depth -= 1
        elif kind == "instruction":
            validate_non_clifford_instruction(item)
            cum_measurements += instruction_num_measurements(str(item))
        elif kind == "preselect":
            has_preselect = True
            if repeat_depth > 0:
                raise SyntaxError(
                    f"PRESELECT cannot appear inside a REPEAT block in "
                    f"GADGET {gadget_name!r}{_at(item)}; unroll the REPEAT or "
                    f"move the PRESELECT outside"
                )
            for cond in item.conditions:
                match cond:
                    case MeasurementRecordTarget(offset):
                        if offset < 1 or offset > cum_measurements:
                            raise SyntaxError(
                                f"PRESELECT rec[-{offset}] in GADGET {gadget_name!r}{_at(item)} "
                                f"refers to a measurement that has not occurred yet "
                                f"(only {cum_measurements} measurement(s) so far)"
                            )
                    case PhysicalMeasurementTarget(index):
                        if index < 0 or index >= cum_measurements:
                            raise SyntaxError(
                                f"PRESELECT M{index} in GADGET {gadget_name!r}{_at(item)} "
                                f"refers to a measurement that has not occurred yet "
                                f"(only {cum_measurements} measurement(s) so far)"
                            )
                    case _:
                        # InputVirtualTarget / OutputVirtualTarget — virtual
                        # stabilizer measurements are not internal physical
                        # measurements and cannot be preselected on.
                        raise SyntaxError(
                            f"PRESELECT in GADGET {gadget_name!r}{_at(item)} requires an "
                            f"internal physical measurement reference "
                            f"(rec[-k] or M<i>); virtual stabilizer measurements "
                            f"(IN<p>.S<s> / OUT<p>.S<s>) are not allowed"
                        )

    if not check_input_isolation or not has_preselect or not input_qubits:
        return

    # Second pass: warn (not error) if any instruction before the last
    # PRESELECT touches an INPUT qubit.  This means the preselect retry
    # simulator cannot be used — only the resample (static) simulator
    # is safe.  We emit a warning instead of an error because the
    # resample mode handles it correctly.
    seen_last_preselect = False
    for _kind, item in reversed(list(_walk_preselect_aware(body))):
        if isinstance(item, PreselectStatement):
            if not seen_last_preselect:
                seen_last_preselect = True
            continue
        if not seen_last_preselect:
            continue
        if isinstance(item, Instruction):
            touched = {
                target.index for target in item.targets
                if isinstance(target, (QubitTarget, PauliTarget, LossTarget))
            }
            overlap = touched & input_qubits
            if overlap:
                warnings.warn(
                    f"Instruction '{item.name}' in GADGET {gadget_name!r} "
                    f"touches INPUT qubit(s) {sorted(overlap)} before the "
                    f"last PRESELECT. The preselect retry simulator "
                    f"(--simulator preselect) cannot safely retry this "
                    f"circuit; use --simulator static (resample mode) "
                    f"instead.",
                    stacklevel=2,
                )
                return


def validate_port_ordering(body: list[Any], gadget_name: str) -> None:
    """Raise SyntaxError if INPUT/OUTPUT ports violate the required ordering.

    The measurement layout convention requires:
      1. All INPUT ports appear before any circuit instruction.
      2. All OUTPUT ports appear after all circuit instructions.

    Gate instructions, noise instructions, and REPEAT blocks must all
    appear between INPUT and OUTPUT.  Only CHECK, READOUT, ERROR,
    CONDITIONAL, VIRTUAL, and PROPAGATE statements may appear after OUTPUT.
    """
    seen_instruction = False
    seen_output = False
    for item in body:
        match item:
            case Instruction():
                name = item.name.upper()
                if name in ANNOTATION_INSTRUCTIONS:
                    continue
                seen_instruction = True
                if seen_output:
                    raise SyntaxError(
                        f"instruction '{item.name}' appears after an OUTPUT "
                        f"port in GADGET {gadget_name!r}{_at(item)}; all OUTPUT "
                        f"ports must come after all circuit and noise instructions"
                    )
            case InputPort():
                if seen_instruction:
                    raise SyntaxError(
                        f"INPUT port appears after a circuit instruction in "
                        f"GADGET {gadget_name!r}{_at(item)}; all INPUT ports must "
                        f"come before any circuit instruction"
                    )
                if seen_output:
                    raise SyntaxError(
                        f"INPUT port appears after an OUTPUT port in "
                        f"GADGET {gadget_name!r}{_at(item)}; all INPUT ports must "
                        f"come before all OUTPUT ports"
                    )
            case OutputPort():
                seen_output = True
            case RepeatBlock():
                seen_instruction = True
                if seen_output:
                    raise SyntaxError(
                        f"REPEAT block appears after an OUTPUT port in "
                        f"GADGET {gadget_name!r}{_at(item)}; all OUTPUT ports must "
                        f"come after all circuit instructions"
                    )


def validate_gadget_body(
    body: list[Any], gadget_name: str, *, decorators: Sequence[Decorator] = ()
) -> None:
    """Run every GADGET-body validator.

    The order is significant: each validator raises on its first violation, so
    it decides which message a body with several problems reports.
    """
    private = is_private(decorators)
    validate_port_ordering(body, gadget_name)
    validate_conditional_after_output(body, gadget_name)
    validate_propagate_after_output(body, gadget_name)
    validate_preselect(body, gadget_name, check_input_isolation=not private)


def validate_metadata(
    body: Sequence[object], *, context: Literal["GADGET", "COMPOSE", "PROGRAM"]
) -> None:
    """Validate metadata values and targets in a body, recursively through REPEAT.

    ``context`` is the enclosing block kind, not the name of its definition.
    For example, ``validate_metadata(program.body, context="PROGRAM")`` can
    validate statements constructed by a custom tool without parsing a file.

    Raises ``ValueError`` for invalid context or metadata values, and
    ``SyntaxError`` when an annotated statement has no corresponding output
    record. This does not validate the enclosing definition's decorators or
    other body semantics such as wire bindings.
    """
    if context not in ("GADGET", "COMPOSE", "PROGRAM"):
        raise ValueError("metadata context must be GADGET, COMPOSE, or PROGRAM")
    for item in body:
        values = metadata_from(getattr(item, "decorators", ()))
        if values:
            if context == "PROGRAM":
                supported = isinstance(item, (Instruction, GadgetApplication, RepeatBlock))
            else:
                supported = isinstance(
                    item, (InputPort, OutputPort, CheckStatement, ReadoutStatement, ErrorStatement, LossStatement)
                ) or (
                    context == "GADGET"
                    and isinstance(item, Instruction)
                    and instruction_num_measurements(str(item)) > 0
                )
            if not supported:
                raise SyntaxError(f"@METADATA has no output record on {type(item).__name__}{_at(item)}")
        if isinstance(item, RepeatBlock):
            validate_metadata(item.body, context=context)


def validate_definitions(definitions: Sequence[Definition]) -> None:
    """Run the body validators on parsed definitions, in source order.

    Each REPEAT body is checked innermost first, then the enclosing GADGET body.
    """
    for definition in definitions:
        metadata_from(definition.decorators)
        if any(item.name in ("START", "DELAY") for item in getattr(definition, "decorators", ())):
            raise SyntaxError("START and DELAY belong on PROGRAM calls, not definitions")
        _validate_clifford_proxy(definition)
        if isinstance(definition, CodeDefinition):
            records: list[LogicalOperator | PauliProduct] = [*definition.logicals, *definition.stabilizers]
            for record in records:
                metadata_from(record.decorators)
                if any(decorator.name not in METADATA_DECORATORS for decorator in record.decorators):
                    raise SyntaxError("only @METADATA and @METADATA_OVERRIDE are supported on LOGICAL and STABILIZER")
            continue
        validate_metadata(
            definition.body,
            context=(
                "PROGRAM" if isinstance(definition, ProgramDefinition)
                else "GADGET" if isinstance(definition, GadgetDefinition)
                else "COMPOSE"
            ),
        )
        if not isinstance(definition, ProgramDefinition):
            def reject_timing(body: list[Any]) -> None:
                for item in body:
                    if any(decorator.name in ("START", "DELAY") for decorator in getattr(item, "decorators", ())):
                        raise SyntaxError("START and DELAY are only supported inside PROGRAM blocks")
                    if isinstance(item, RepeatBlock):
                        reject_timing(item.body)
            reject_timing(definition.body)
        _validate_repeat_bodies(definition.body)
        if isinstance(definition, GadgetDefinition):
            validate_gadget_body(definition.body, definition.name, decorators=definition.decorators)


def _validate_repeat_bodies(body: list[Any]) -> None:
    for item in body:
        if isinstance(item, RepeatBlock):
            _validate_repeat_bodies(item.body)
            validate_repeat_body(item.body)
