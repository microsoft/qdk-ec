"""Build a composed ``JitGadgetType`` from a ``COMPOSE`` definition.

The compose builder constructs a ``JitLibrary`` with mock boundary gadgets
(to close off dangling ports), runs the Rust JIT compiler to produce a
complete ``Library``, then calls ``merge()`` on only the real (non-mock)
gadgets.  The ``merge()`` function handles observable propagation, check
classification, and error mapping — producing a ``MergedGadget`` that is
converted to a ``JitGadgetType``.
"""

# pylint: disable=no-member


from typing import TYPE_CHECKING, Callable, Mapping, Sequence

if TYPE_CHECKING:
    from deq.transpiler.jit_library_builder import JitGadgetArtifacts
    from deq.transpiler.loss.api import LossModel

import deq.proto.deq_bin_pb2 as pb
import deq.proto.deq_jit_pb2 as jit_pb
import deq.proto.util_pb2 as util_pb

from deq.circuit.body_validation import is_private
from deq.circuit.metadata import METADATA_DECORATORS, metadata_from
from deqagram import (
    CodeDefinition,
    ComposeDefinition,
    ComposeStatement,
    ConditionalCorrection,
    ConditionalStatement,
    ErrorStatement,
    GadgetApplication,
    GadgetDefinition,
    GadgetStatement,
    InputPort,
    Instruction,
    MeasurementRecordTarget,
    MeasurementRefTarget,
    OutputPort,
    PauliTarget,
    LossTarget,
    LossStatement,
    PhysicalMeasurementTarget,
    PreselectStatement,
    QubitTarget,
    ReadoutStatement,
    ReadoutTargetItem,
    RepeatBlock,
    Target,
)
from deq.compiler.jit_compiler import static_jit_compiler
from deq.spec.canonical import merge
from deq.transpiler.jit_transpiler import (
    flatten_body,
    is_simulation_only,
    num_frame_columns,
)
from deq.transpiler.circuits.metadata import instruction_num_measurements

# ---------------------------------------------------------------------------
# COMPOSE validation
# ---------------------------------------------------------------------------


def validate_compose(
    compose: ComposeDefinition,
    *,
    gadget_definitions: Mapping[str, GadgetDefinition],
    compose_definitions: Mapping[str, ComposeDefinition],
) -> None:
    """Validate a ``COMPOSE`` definition or raise ``ValueError``.

    Rejects decorators other than ``@GTYPE``, ``@REPROPAGATE``, ``@PRIVATE``,
    ``@METADATA``, and ``@METADATA_OVERRIDE``,
    raw Stim instructions, forward references, and unsupported statement
    types.  Also checks that each gadget/compose application has a
    target count consistent with the sub-definition's port counts.

    ``gadget_definitions`` and ``compose_definitions`` map the *already
    declared* gadget/compose names visible to ``compose``. Names declared
    later in the file are not visible.
    """
    unsupported = [
        d for d in compose.decorators if d.name not in {"GTYPE", "REPROPAGATE", "PRIVATE"} | METADATA_DECORATORS
    ]
    if unsupported:
        names = ", ".join(d.name for d in unsupported)
        raise ValueError(
            f"COMPOSE {compose.name!r}: only @GTYPE, @REPROPAGATE, @PRIVATE, @METADATA and @METADATA_OVERRIDE are "
            f"supported on COMPOSE definitions (got @{names})"
        )

    is_private(compose.decorators)
    for deco in compose.decorators:
        if deco.name == "REPROPAGATE" and deco.arguments:
            raise ValueError(
                f"COMPOSE {compose.name!r}: @REPROPAGATE takes no arguments "
                f"(got {deco.arguments!r})"
            )
    if compose.action is not None and has_repropagate(compose):
        raise ValueError(
            f"COMPOSE {compose.name!r}: @REPROPAGATE cannot be combined with ACTION; "
            "remove @REPROPAGATE, since the ACTION already derives the composite "
            "frames from the inlined circuit"
        )

    declared_names = set(gadget_definitions) | set(compose_definitions)

    def _lookup(name: str) -> GadgetDefinition | ComposeDefinition:
        if name in gadget_definitions:
            return gadget_definitions[name]
        return compose_definitions[name]

    def _check_body(items: list, where: str) -> None:
        for stmt in items:
            if isinstance(stmt, GadgetApplication):
                if stmt.gadget_name not in declared_names:
                    raise ValueError(
                        f"COMPOSE {compose.name!r}{where}: unknown gadget "
                        f"{stmt.gadget_name!r}; gadgets/composes must be "
                        f"declared before they are used"
                    )
                _check_explicit_application(compose, stmt, _lookup, where)
                continue
            if isinstance(stmt, RepeatBlock):
                _check_body(stmt.body, where + " (inside REPEAT)")
                continue
            if isinstance(stmt, (InputPort, OutputPort)):
                continue
            if isinstance(stmt, ConditionalCorrection):
                continue
            if isinstance(stmt, Instruction):
                if stmt.name in declared_names:
                    _check_shortcut_application(compose, stmt, _lookup, where)
                    continue
                raise ValueError(
                    f"COMPOSE {compose.name!r}{where}: raw Stim instruction "
                    f"{stmt.name!r} is not supported in a COMPOSE body; "
                    f"COMPOSE may only contain GADGET/COMPOSE applications, "
                    f"REPEAT blocks, INPUT and OUTPUT declarations"
                )
            raise ValueError(
                f"COMPOSE {compose.name!r}{where}: unsupported statement "
                f"{type(stmt).__name__}; COMPOSE may only contain "
                f"GADGET/COMPOSE applications, REPEAT blocks, INPUT and "
                f"OUTPUT declarations"
            )

    _check_body(compose.body, "")

    if has_repropagate(compose):
        contracted = _first_descendant(
            compose,
            gadget_definitions,
            compose_definitions,
            lambda definition: definition.action is not None,
        )
        if contracted is not None:
            raise ValueError(
                f"COMPOSE {compose.name!r}: @REPROPAGATE cannot inline {contracted}, "
                "which declares ACTION; @REPROPAGATE ignores child contracts and their "
                f"READOUT AUTO equations, so replace @REPROPAGATE with an ACTION on "
                f"COMPOSE {compose.name!r}"
            )


def _format_compose_loc(compose: ComposeDefinition) -> str:
    return f" ({compose.source_file})" if compose.source_file is not None else ""


def _check_shortcut_application(
    compose: ComposeDefinition,
    inst: Instruction,
    lookup: Callable[[str], GadgetDefinition | ComposeDefinition],
    where: str,
) -> None:
    """Validate a shortcut-form gadget application: ``Name 0 1 2 ...``.

    The number of qubit targets must equal ``max(n_in, n_out)``, where
    ``n_in`` and ``n_out`` are the sub-definition's INPUT and OUTPUT
    port counts.  Each port at the application level corresponds to
    exactly one target; under-supplied targets cause silent dropping
    of wires, and over-supplied targets are silently ignored — both
    leading to confusing downstream errors.
    """
    sub_def = lookup(inst.name)
    n_in = len(sub_def.input_ports)
    n_out = len(sub_def.output_ports)
    expected = max(n_in, n_out)
    qubit_targets = [t for t in inst.targets if isinstance(t, QubitTarget)]
    if len(qubit_targets) == expected:
        return
    loc = _format_compose_loc(compose)
    raise ValueError(
        f"COMPOSE {compose.name!r}{loc}{where}: gadget application "
        f"{inst.name!r} has {len(qubit_targets)} target(s), but "
        f"{inst.name!r} declares {n_in} INPUT port(s) and {n_out} "
        f"OUTPUT port(s); the shortcut form requires exactly "
        f"{expected} target(s) (= max(INPUT ports, OUTPUT ports)). "
        f"Use the explicit form '{inst.name} IN(...) OUT(...)' if "
        f"you need different wires for the inputs and outputs."
    )


def _check_explicit_application(
    compose: ComposeDefinition,
    app: GadgetApplication,
    lookup: Callable[[str], GadgetDefinition | ComposeDefinition],
    where: str,
) -> None:
    """Validate an explicit-form gadget application.

    The explicit form is one of ``Name IN(...) OUT(...)``,
    ``Name IN(...)``, ``Name OUT(...)``, or ``Name()``.  The number of
    wires inside each ``IN(...)`` / ``OUT(...)`` clause must equal the
    sub-definition's INPUT / OUTPUT port count.  An omitted clause is
    treated as zero wires (so the corresponding port count must also
    be zero).
    """
    sub_def = lookup(app.gadget_name)
    n_in = len(sub_def.input_ports)
    n_out = len(sub_def.output_ports)
    actual_in = len(app.in_indices) if app.in_indices is not None else 0
    actual_out = len(app.out_indices) if app.out_indices is not None else 0
    if actual_in == n_in and actual_out == n_out:
        return
    loc = _format_compose_loc(compose)
    line_loc = f" line {app.source_line}" if app.source_line is not None else ""
    raise ValueError(
        f"COMPOSE {compose.name!r}{loc}{where}{line_loc}: gadget "
        f"application {app.gadget_name!r} declares {actual_in} IN "
        f"wire(s) and {actual_out} OUT wire(s), but {app.gadget_name!r} "
        f"declares {n_in} INPUT port(s) and {n_out} OUTPUT port(s); "
        f"each IN/OUT clause must list one wire per port."
    )


def _instruction_to_application(
    inst: Instruction,
    *,
    sub_def: GadgetDefinition | ComposeDefinition,
) -> GadgetApplication:
    indices = [t.index for t in inst.targets if isinstance(t, QubitTarget)]
    n_in = len(sub_def.input_ports)
    n_out = len(sub_def.output_ports)
    return GadgetApplication(
        gadget_name=inst.name,
        in_indices=indices[:n_in],
        out_indices=indices[:n_out],
    )


def _expand_compose_body(
    body: list,
    *,
    gadget_definitions: Mapping[str, GadgetDefinition],
    compose_definitions: Mapping[str, ComposeDefinition],
) -> tuple[
    list[InputPort],
    list[OutputPort],
    list[GadgetApplication | ConditionalCorrection],
]:
    """Flatten a compose body into ``(inputs, outputs, ordered_items)``.

    ``ordered_items`` preserves source order across both gadget
    applications and ``CONDITIONAL`` pseudo-instructions, so the
    consumer can interleave synthetic identity gadgets at the right
    program positions.
    """
    inputs: list[InputPort] = []
    outputs: list[OutputPort] = []
    items: list[GadgetApplication | ConditionalCorrection] = []

    def _lookup(name: str) -> GadgetDefinition | ComposeDefinition | None:
        if name in gadget_definitions:
            return gadget_definitions[name]
        if name in compose_definitions:
            return compose_definitions[name]
        return None

    def _walk(stmts: list) -> None:
        for stmt in stmts:
            if isinstance(stmt, InputPort):
                inputs.append(stmt)
            elif isinstance(stmt, OutputPort):
                outputs.append(stmt)
            elif isinstance(stmt, GadgetApplication):
                if stmt.is_shortcut:
                    sub_def = _lookup(stmt.gadget_name)
                    if sub_def is None:
                        items.append(stmt)
                    else:
                        indices = list(stmt.in_indices or [])
                        n_in = len(sub_def.input_ports)
                        n_out = len(sub_def.output_ports)
                        items.append(
                            GadgetApplication(
                                gadget_name=stmt.gadget_name,
                                in_indices=indices[:n_in],
                                out_indices=indices[:n_out],
                            )
                        )
                else:
                    items.append(stmt)
            elif isinstance(stmt, ConditionalCorrection):
                items.append(stmt)
            elif isinstance(stmt, Instruction):
                sub_def = _lookup(stmt.name)
                if sub_def is not None:
                    items.append(_instruction_to_application(stmt, sub_def=sub_def))
            elif isinstance(stmt, RepeatBlock):
                for _ in range(stmt.count):
                    _walk(stmt.body)

    _walk(body)
    return inputs, outputs, items


def validated_compose_body(
    compose: ComposeDefinition,
    *,
    gadget_definitions: Mapping[str, GadgetDefinition],
    compose_definitions: Mapping[str, ComposeDefinition],
) -> tuple[
    list[InputPort],
    list[OutputPort],
    list[GadgetApplication | ConditionalCorrection],
]:
    """Expand applications and validate their shared port/wire interface."""
    validate_compose(
        compose,
        gadget_definitions=gadget_definitions,
        compose_definitions=compose_definitions,
    )
    inputs, outputs, items = _expand_compose_body(
        list(compose.body),
        gadget_definitions=gadget_definitions,
        compose_definitions=compose_definitions,
    )
    # The validators only care about real gadget applications; conditional
    # corrections sit between gadgets and do not change the wire's port
    # type or producer/consumer count.
    apps = [it for it in items if isinstance(it, GadgetApplication)]

    # ── Validate port-type compatibility between consecutive gadgets ──
    _validate_compose_port_types(
        compose,
        inputs,
        apps,
        gadget_definitions=gadget_definitions,
        compose_definitions=compose_definitions,
    )

    # ── Validate that no wire is bound to multiple INPUT or OUTPUT ──
    # ports.  Duplicate bindings (especially on OUTPUT) collapse in the
    # set-based dangling-output check below, but cause the Rust JIT
    # compiler to panic when the second consumer of the same source
    # port indexes an already-emptied check vector.
    _validate_compose_no_duplicate_port_wires(compose, inputs, outputs)

    # ── Validate that all live wires are declared as OUTPUT ──
    # Without this, a dangling wire causes the JIT compiler to block
    # forever waiting for a consumer of that port.
    _validate_compose_no_dangling_outputs(
        compose,
        inputs,
        outputs,
        apps,
        gadget_definitions=gadget_definitions,
        compose_definitions=compose_definitions,
    )
    return inputs, outputs, items


# ===================================================================
# Port-type compatibility validation
# ===================================================================


def _validate_compose_port_types(
    compose: ComposeDefinition,
    inputs: list[InputPort],
    apps: list[GadgetApplication],
    *,
    gadget_definitions: Mapping[str, GadgetDefinition],
    compose_definitions: Mapping[str, ComposeDefinition],
) -> None:
    """Check that consecutive gadgets in a COMPOSE have matching port types.

    Raises ``ValueError`` with a clear message identifying which gadget
    application has a port-type mismatch and what the expected/actual
    code names are.
    """
    compose_name = compose.name

    def _get_def(
        name: str,
    ) -> GadgetDefinition | ComposeDefinition:
        if name in gadget_definitions:
            return gadget_definitions[name]
        return compose_definitions[name]

    # Map wire index → (code_name, producer_description)
    wire_code: dict[int, tuple[str, str]] = {}

    for inp in inputs:
        for wire in inp.qubit_indices:
            wire_code[wire] = (inp.code_name, f"COMPOSE INPUT ({inp.code_name})")

    for app_idx, app in enumerate(apps):
        sub_def = _get_def(app.gadget_name)
        in_ports = sub_def.input_ports
        in_wires = list(app.in_indices or [])

        for port_idx, wire in enumerate(in_wires):
            if wire not in wire_code:
                continue
            if port_idx >= len(in_ports):
                continue
            expected_code = in_ports[port_idx].code_name
            actual_code, producer = wire_code[wire]
            if expected_code != actual_code:
                loc_parts: list[str] = []
                if compose.source_file is not None:
                    loc_parts.append(compose.source_file)
                if app.source_line is not None:
                    loc_parts.append(f"line {app.source_line}")
                loc = f" ({', '.join(loc_parts)})" if loc_parts else ""
                raise ValueError(
                    f"COMPOSE {compose_name!r}: port type mismatch at "
                    f"step {app_idx + 1} ({app.gadget_name!r}){loc}, "
                    f"input port {port_idx}:\n"
                    f"  expected: {expected_code!r} "
                    f"(required by {app.gadget_name}'s INPUT)\n"
                    f"  got:      {actual_code!r} "
                    f"(produced by {producer})"
                )

        # Update wire_code with this gadget's outputs.
        out_ports = sub_def.output_ports
        out_wires = list(app.out_indices or [])
        for port_idx, wire in enumerate(out_wires):
            if port_idx < len(out_ports):
                wire_code[wire] = (
                    out_ports[port_idx].code_name,
                    f"step {app_idx + 1} ({app.gadget_name})",
                )


# ===================================================================
# Duplicate INPUT/OUTPUT wire detection
# ===================================================================


def _validate_compose_no_duplicate_port_wires(
    compose: ComposeDefinition,
    inputs: list[InputPort],
    outputs: list[OutputPort],
) -> None:
    """Reject COMPOSE blocks that bind the same wire to multiple INPUT or
    OUTPUT ports.

    A duplicate ``OUTPUT`` binding (e.g. ``OUTPUT Rep 0`` declared twice) is
    silently accepted by the dangling-output check (which compares wire
    *sets*), but slips through to the Rust JIT compiler where the second
    consumer of the same source port indexes an already-emptied check
    vector and panics.  Duplicate ``INPUT`` bindings have the analogous
    failure mode.  Reject both cases here with a clear ``ValueError`` so
    the user gets a structured diagnostic rather than a native panic.
    """

    def _check(ports: list, kind: str) -> None:
        seen: dict[int, str] = {}
        duplicates: list[tuple[int, str, str]] = []
        for port in ports:
            for wire in port.qubit_indices:
                if wire in seen:
                    duplicates.append((wire, seen[wire], port.code_name))
                else:
                    seen[wire] = port.code_name
        if not duplicates:
            return
        loc = _format_compose_loc(compose)
        msg_lines = [
            f"COMPOSE {compose.name!r}{loc}: wire bound to multiple "
            f"{kind} ports; each wire may appear in at most one {kind} "
            f"declaration.",
        ]
        for wire, first_code, second_code in duplicates:
            msg_lines.append(
                f"    wire {wire}: declared as {kind} {first_code} "
                f"and again as {kind} {second_code}"
            )
        raise ValueError("\n".join(msg_lines))

    _check(inputs, "INPUT")
    _check(outputs, "OUTPUT")


# ===================================================================
# Dangling-output detection
# ===================================================================


def _validate_compose_no_dangling_outputs(
    compose: ComposeDefinition,
    inputs: list[InputPort],
    outputs: list[OutputPort],
    apps: list[GadgetApplication],
    *,
    gadget_definitions: Mapping[str, GadgetDefinition],
    compose_definitions: Mapping[str, ComposeDefinition],
) -> None:
    """Check that every wire still live after the body is declared as ``OUTPUT``.

    A wire is *live* at the end of the body if its most recent producer
    (an ``INPUT`` declaration or a sub-gadget's output port) has not been
    consumed by any subsequent sub-gadget application.  Live wires must
    match the wires declared in the COMPOSE's ``OUTPUT`` statements.

    If they do not match, raises ``ValueError`` with a clear message
    listing the offending wires.  Without this check, the Rust JIT
    compiler would block forever waiting for a consumer of the dangling
    port.
    """

    def _get_def(name: str) -> GadgetDefinition | ComposeDefinition:
        if name in gadget_definitions:
            return gadget_definitions[name]
        return compose_definitions[name]

    # ``live`` maps a wire to the producer that currently owns it (the
    # most recent INPUT or sub-gadget output that wrote that wire).
    # ``intermediate_dangling`` collects producers that were overwritten
    # before any subsequent gadget consumed them — these correspond to
    # JIT-level output ports that have no downstream connector and would
    # otherwise cause the Rust JIT compiler to block forever waiting for
    # a consumer.
    live: dict[int, str] = {}
    intermediate_dangling: list[tuple[int, str]] = []

    def _produce(wire: int, producer: str) -> None:
        if wire in live:
            intermediate_dangling.append((wire, live[wire]))
        live[wire] = producer

    for inp in inputs:
        for wire in inp.qubit_indices:
            _produce(wire, f"COMPOSE INPUT ({inp.code_name})")

    for app_idx, app in enumerate(apps):
        sub_def = _get_def(app.gadget_name)
        n_in = len(sub_def.input_ports)
        n_out = len(sub_def.output_ports)
        for wire in list(app.in_indices or [])[:n_in]:
            live.pop(wire, None)
        for port_idx, wire in enumerate(list(app.out_indices or [])[:n_out]):
            _produce(
                wire,
                f"step {app_idx + 1} ({app.gadget_name}, output port {port_idx})",
            )

    declared: dict[int, str] = {}
    for out in outputs:
        for wire in out.qubit_indices:
            declared[wire] = out.code_name

    dangling = sorted(set(live) - set(declared))
    missing = sorted(set(declared) - set(live))
    if not dangling and not missing and not intermediate_dangling:
        return

    loc = f" ({compose.source_file})" if compose.source_file is not None else ""
    msg_lines = [
        f"COMPOSE {compose.name!r}{loc}: declared OUTPUT ports do not "
        f"match the wires that are still live at the end of the body.",
    ]
    if intermediate_dangling:
        msg_lines.append(
            "  Dangling wires (produced but overwritten before any "
            "later gadget consumed them — the JIT compiler would block "
            "forever waiting for a consumer of these ports):"
        )
        for wire, producer in intermediate_dangling:
            msg_lines.append(f"    wire {wire}: produced by {producer}")
    if dangling:
        msg_lines.append(
            "  Dangling wires (live at end of body but not declared as "
            "OUTPUT — must be either consumed by a later gadget or "
            "exposed via OUTPUT):"
        )
        for wire in dangling:
            msg_lines.append(f"    wire {wire}: produced by {live[wire]}")
    if missing:
        msg_lines.append(
            "  Declared OUTPUT wires that no gadget produces (or that "
            "were consumed by a later gadget):"
        )
        for wire in missing:
            msg_lines.append(f"    wire {wire}: declared as OUTPUT {declared[wire]}")
    raise ValueError("\n".join(msg_lines))


# ===================================================================
# Compose body expansion (recursive, with dense qubit remapping)
# ===================================================================
#
# These helpers inline a COMPOSE body into a flat
# (input_ports, circuit, output_ports) triple as if it were a single
# GADGET.  They are used by the annotate tool (to render a COMPOSE
# as an inlined GADGET block), by the @REPROPAGATE compose path
# (to recompute propagation matrices from circuit flow), and by
# COMPOSE ACTION synthesis.


def _flatten_compose_apps_with_bindings(
    body: Sequence[ComposeStatement],
    known_names: set[str],
) -> list[tuple[str, list[int], list[int]]]:
    """Flatten a compose body into ``(name, in_wires, out_wires)`` tuples.

    ``REPEAT`` blocks are unrolled.  Shortcut applications (``Idle 0``)
    are recognized by matching the instruction name against *known_names*.
    """
    result: list[tuple[str, list[int], list[int]]] = []
    for stmt in body:
        if isinstance(stmt, RepeatBlock):
            sub = _flatten_compose_apps_with_bindings(list(stmt.body), known_names)
            for _ in range(stmt.count):
                result.extend(sub)
        elif isinstance(stmt, GadgetApplication):
            in_wires = list(stmt.in_indices) if stmt.in_indices is not None else []
            out_wires = list(stmt.out_indices) if stmt.out_indices is not None else []
            result.append((stmt.gadget_name, in_wires, out_wires))
        elif isinstance(stmt, Instruction) and stmt.name in known_names:
            wires = [t.index for t in stmt.targets if isinstance(t, QubitTarget)]
            result.append((stmt.name, wires, wires))
    return result


def _expand_definition(
    name: str,
    gadget_defs: Mapping[str, GadgetDefinition],
    compose_defs: Mapping[str, ComposeDefinition],
    known_names: set[str],
    codes: Mapping[str, CodeDefinition],
) -> tuple[list[InputPort], list[GadgetStatement], list[OutputPort]]:
    """Expand a single definition into ``(input_ports, circuit, output_ports)``.

    For a ``GADGET``, returns its raw ports, all decorated instruction views,
    and ``READOUT`` statements (with absolute ``M<i>`` measurement references
    rewritten to relative ``rec[-k]`` references so they remain valid when the
    body is inlined into a larger COMPOSE). For a ``COMPOSE``, recursively
    expands with qubit remapping. Consumers select a concrete view with
    :func:`flatten_body`.
    """
    if name in gadget_defs:
        gadget = gadget_defs[name]
        flat = _flatten_body_all_views(list(gadget.body))
        inputs = [s for s in flat if isinstance(s, InputPort)]
        outputs = [s for s in flat if isinstance(s, OutputPort)]
        circuit: list[GadgetStatement] = []
        running = 0
        for s in flat:
            if isinstance(s, Instruction):
                circuit.append(s)
                if not is_simulation_only(s):
                    running += instruction_num_measurements(str(s))
            elif isinstance(s, ReadoutStatement):
                circuit.append(_relativize_readout(s, running))
            elif isinstance(s, PreselectStatement):
                # Absolute ``M<i>`` targets are rebased later, when the
                # sub-gadget is inlined into an outer COMPOSE (see
                # ``expand_compose_circuit``).  Preserve the statement
                # here so the rebase step has something to work with.
                circuit.append(s)
        return inputs, circuit, outputs
    if name in compose_defs:
        return expand_compose_circuit(
            compose_defs[name],
            gadget_defs,
            compose_defs,
            known_names,
            codes,
        )
    return [], [], []


def _flatten_body_all_views(
    statements: Sequence[GadgetStatement],
) -> list[GadgetStatement]:
    """Unroll repeats without filtering simulation/decode decorators."""
    flattened: list[GadgetStatement] = []
    for statement in statements:
        if isinstance(statement, RepeatBlock):
            for _ in range(statement.count):
                flattened.extend(_flatten_body_all_views(statement.body))
        else:
            flattened.append(statement)
    return flattened


def _relativize_readout(stmt: ReadoutStatement, running: int) -> ReadoutStatement:
    """Translate ``M<i>`` targets in *stmt* to ``rec[-(running - i)]``.

    *running* is the number of internal physical measurements emitted
    in the enclosing GADGET body strictly before *stmt*.  After the
    rewrite, the readout's measurement references survive inlining
    into a larger COMPOSE body unchanged: ``rec[-k]`` is always
    interpreted relative to the position of the READOUT statement at
    decode time, so it continues to point at the same physical
    measurement event regardless of how much code precedes the sub-
    gadget in the inlined body.
    """
    new_targets: list[ReadoutTargetItem] = []
    for target in stmt.targets:
        if isinstance(target, PhysicalMeasurementTarget):
            new_targets.append(MeasurementRecordTarget(offset=running - target.index))
        else:
            new_targets.append(target)
    return ReadoutStatement(
        targets=new_targets,
        flip=stmt.flip,
        decorators=list(stmt.decorators),
        auto=stmt.auto,
    )


def expand_compose_circuit(
    compose: ComposeDefinition,
    gadget_defs: Mapping[str, GadgetDefinition],
    compose_defs: Mapping[str, ComposeDefinition],
    known_names: set[str],
    codes: Mapping[str, CodeDefinition],
) -> tuple[list[InputPort], list[GadgetStatement], list[OutputPort]]:
    """Recursively expand all instruction views with dense qubit remapping.

    Port data qubits are numbered ``0 .. total_data-1`` (dense).
    Ancilla qubits follow starting at ``total_data``.
    """
    compose_inputs = compose.input_ports
    compose_outputs = compose.output_ports

    # Determine all compose-level wires and their qubit ranges.
    # Wires are discovered from compose INPUT/OUTPUT ports and from
    # sub-gadget application bindings (for composes without explicit ports).
    wire_code: dict[int, str] = {}
    for port in compose_inputs:
        for wire_idx in port.qubit_indices:
            wire_code[wire_idx] = port.code_name
    for port in compose_outputs:
        for wire_idx in port.qubit_indices:
            wire_code.setdefault(wire_idx, port.code_name)

    # Infer wire codes from sub-gadget bindings when compose has no
    # explicit INPUT/OUTPUT for a wire.
    apps = _flatten_compose_apps_with_bindings(list(compose.body), known_names)
    for app_name, in_wires, out_wires in apps:
        sub_def_inputs: list[InputPort] = []
        sub_def_outputs: list[OutputPort] = []
        if app_name in gadget_defs:
            flat = flatten_body(list(gadget_defs[app_name].body))
            sub_def_inputs = [s for s in flat if isinstance(s, InputPort)]
            sub_def_outputs = [s for s in flat if isinstance(s, OutputPort)]
        elif app_name in compose_defs:
            sub_body = compose_defs[app_name].body
            sub_def_inputs = [s for s in sub_body if isinstance(s, InputPort)]
            sub_def_outputs = [s for s in sub_body if isinstance(s, OutputPort)]
        for port_idx, wire_idx in enumerate(in_wires):
            if wire_idx not in wire_code and port_idx < len(sub_def_inputs):
                wire_code[wire_idx] = sub_def_inputs[port_idx].code_name
        for port_idx, wire_idx in enumerate(out_wires):
            if wire_idx not in wire_code and port_idx < len(sub_def_outputs):
                wire_code[wire_idx] = sub_def_outputs[port_idx].code_name

    sorted_wires = sorted(wire_code)
    wire_n = {w: codes[wire_code[w]].n for w in sorted_wires}

    # A wire's code (and therefore its qubit count) can change as
    # sub-gadgets run. Pre-compute the
    # maximum qubit count each wire ever holds so we can allocate
    # enough contiguous dense indices to cover its peak size.
    wire_max_n: dict[int, int] = dict(wire_n)
    for app_name, _in_wires, out_wires in apps:
        sub_def_outputs2: list[OutputPort] = []
        if app_name in gadget_defs:
            flat = flatten_body(list(gadget_defs[app_name].body))
            sub_def_outputs2 = [s for s in flat if isinstance(s, OutputPort)]
        elif app_name in compose_defs:
            sub_def_outputs2 = [
                s for s in compose_defs[app_name].body if isinstance(s, OutputPort)
            ]
        for port_idx, wire_idx in enumerate(out_wires):
            if port_idx < len(sub_def_outputs2) and wire_idx in wire_max_n:
                new_n = codes[sub_def_outputs2[port_idx].code_name].n
                if new_n > wire_max_n[wire_idx]:
                    wire_max_n[wire_idx] = new_n

    wire_offset: dict[int, int] = {}
    cursor = 0
    for w in sorted_wires:
        wire_offset[w] = cursor
        cursor += wire_max_n[w]
    total_data = cursor

    # Build compose-level ports with dense qubit indices.
    dense_inputs: list[InputPort] = []
    for port in compose_inputs:
        wire_idx = port.qubit_indices[0]
        off = wire_offset[wire_idx]
        n = wire_n[wire_idx]
        dense_inputs.append(
            InputPort(code_name=port.code_name, qubit_indices=list(range(off, off + n)), decorators=list(port.decorators))
        )
    dense_outputs: list[OutputPort] = []
    for port in compose_outputs:
        wire_idx = port.qubit_indices[0]
        off = wire_offset[wire_idx]
        n = wire_n[wire_idx]
        dense_outputs.append(
            OutputPort(
                code_name=port.code_name, qubit_indices=list(range(off, off + n)),
                decorators=list(port.decorators),
            )
        )

    if not apps:
        return dense_inputs, [], dense_outputs

    # Track the current dense qubit indices for each wire, updated after
    # each sub-gadget to reflect output port permutations.
    wire_qubits: dict[int, list[int]] = {}
    for w in sorted_wires:
        off = wire_offset[w]
        n = wire_n[w]
        wire_qubits[w] = list(range(off, off + n))

    # Persistent wire qubits must remain live across subsequent sub-gadgets.
    # Scratch ancillas are fresh for each application: an unreset ancillary
    # state must not leak from one independently defined gadget into the next.
    next_wire_qubit = total_data

    circuit: list[GadgetStatement] = []
    # Running count of physical measurements produced by all inlined
    # instructions so far.  Used to shift each sub-gadget's absolute
    # `M<i>` PRESELECT targets into the synthetic gadget's own
    # measurement numbering.  Relative `rec[-k]` targets are unaffected
    # by inlining because they are measured against the position of
    # each PRESELECT within the inlined statement stream.
    cumulative_meas: int = 0
    for app_name, in_wires, out_wires in apps:
        sub_inputs, sub_stmts, sub_outputs = _expand_definition(
            app_name,
            gadget_defs,
            compose_defs,
            known_names,
            codes,
        )

        # Build qubit remapping: port qubits → dense data indices.
        qmap: dict[int, int] = {}
        mapped_input_wires: set[int] = set()
        for port_idx, wire_idx in enumerate(in_wires):
            if port_idx < len(sub_inputs):
                mapped_input_wires.add(wire_idx)
                current = wire_qubits[wire_idx]
                for local_i, phys_q in enumerate(sub_inputs[port_idx].qubit_indices):
                    if local_i < len(current):
                        qmap[phys_q] = current[local_i]
        for port_idx, wire_idx in enumerate(out_wires):
            if port_idx < len(sub_outputs):
                out_phys_qs = sub_outputs[port_idx].qubit_indices
                current = wire_qubits[wire_idx]
                # If the sub-gadget's output port carries more qubits
                # than the wire currently holds, extend the wire into its
                # reserved dense block.
                offset = wire_offset[wire_idx]
                while len(current) < len(out_phys_qs):
                    current.append(offset + len(current))
                for local_i, phys_q in enumerate(out_phys_qs):
                    if phys_q not in qmap:
                        if wire_idx not in mapped_input_wires:
                            qmap[phys_q] = current[local_i]
                        else:
                            qmap[phys_q] = next_wire_qubit
                            next_wire_qubit += 1

        # Non-port qubits → ancilla indices after data qubits.
        all_qs = _collect_qubit_indices_from_stmts(sub_stmts)
        for q in sorted(all_qs):
            if q not in qmap:
                qmap[q] = next_wire_qubit
                next_wire_qubit += 1

        # Snapshot the cumulative measurement count at the moment this
        # sub-gadget starts inlining so that every PRESELECT authored
        # inside it can rebase its `M<i>` targets by this offset.
        sub_start_meas = cumulative_meas
        for stmt in sub_stmts:
            if isinstance(stmt, Instruction):
                remapped = _remap_instruction(stmt, qmap)
                circuit.append(remapped)
                if not is_simulation_only(remapped):
                    cumulative_meas += instruction_num_measurements(str(remapped))
            elif isinstance(stmt, PreselectStatement):
                circuit.append(_rebase_preselect(stmt, sub_start_meas))
            else:
                circuit.append(stmt)

        # Update wire qubit maps based on output port permutations.
        # The output port's qubit_indices define which sub-gadget-local
        # qubits map to each position in the wire. After remapping
        # through qmap, we get the new dense qubit order for that wire.
        for port_idx, wire_idx in enumerate(out_wires):
            if port_idx < len(sub_outputs):
                new_order: list[int] = []
                for phys_q in sub_outputs[port_idx].qubit_indices:
                    new_order.append(qmap[phys_q])
                wire_qubits[wire_idx] = new_order

    # Rebuild dense_outputs using the final wire qubit order (after
    # all permutations have been applied by sub-gadgets).
    dense_outputs = []
    for port in compose_outputs:
        wire_idx = port.qubit_indices[0]
        dense_outputs.append(
            OutputPort(
                code_name=port.code_name, qubit_indices=list(wire_qubits[wire_idx]),
                decorators=list(port.decorators),
            )
        )

    return dense_inputs, circuit, dense_outputs


def _collect_qubit_indices_from_stmts(
    stmts: Sequence[GadgetStatement],
) -> set[int]:
    """Collect all qubit indices referenced in instructions."""
    indices: set[int] = set()
    for stmt in stmts:
        if isinstance(stmt, Instruction) and stmt.name.upper() != "MPAD":
            for t in stmt.targets:
                if isinstance(t, (QubitTarget, PauliTarget, LossTarget)):
                    indices.add(t.index)
    return indices


def _remap_instruction(stmt: Instruction, qmap: dict[int, int]) -> Instruction:
    """Return a copy of *stmt* with qubit indices remapped via *qmap*."""
    new_targets: list[Target] = []
    for t in stmt.targets:
        if isinstance(t, QubitTarget) and stmt.name.upper() != "MPAD":
            new_targets.append(
                QubitTarget(index=qmap.get(t.index, t.index), inverted=t.inverted)
            )
        elif isinstance(t, PauliTarget):
            new_targets.append(
                PauliTarget(
                    pauli=t.pauli, index=qmap.get(t.index, t.index), inverted=t.inverted
                )
            )
        elif isinstance(t, LossTarget):
            new_targets.append(LossTarget(index=qmap.get(t.index, t.index)))
        else:
            new_targets.append(t)
    return Instruction(
        name=stmt.name,
        tag=stmt.tag,
        arguments=list(stmt.arguments),
        targets=new_targets,
        decorators=list(stmt.decorators),
        source_line=stmt.source_line,
    )


def _rebase_preselect(
    stmt: PreselectStatement,
    sub_start_meas: int,
) -> PreselectStatement:
    """Return a copy of *stmt* with each ``M<i>`` target shifted by
    *sub_start_meas*. Relative ``rec[-k]`` targets are left untouched: their position
    relative to the enclosing SELECT block is preserved by the
    order-preserving inlining.
    """
    new_conditions: list[MeasurementRefTarget] = []
    for cond in stmt.conditions:
        if isinstance(cond, PhysicalMeasurementTarget):
            new_conditions.append(
                PhysicalMeasurementTarget(index=sub_start_meas + cond.index)
            )
        elif isinstance(cond, MeasurementRecordTarget):
            new_conditions.append(cond)
        else:
            # Virtual stabilizer targets are grammar-rejected
            raise TypeError(
                f"PRESELECT condition {cond!r} is not a physical "
                f"measurement reference"
            )
    return PreselectStatement(
        conditions=new_conditions,
        expected_value=stmt.expected_value,
        decorators=list(stmt.decorators),
    )


# ===================================================================
# @REPROPAGATE: inline-circuit compose builder
# ===================================================================


def has_repropagate(compose: ComposeDefinition) -> bool:
    """Return ``True`` if *compose* carries an ``@REPROPAGATE`` decorator."""
    return any(d.name == "REPROPAGATE" for d in compose.decorators)


def _reject_conditionals_under_repropagate(
    compose: ComposeDefinition,
    gadget_definitions: Mapping[str, GadgetDefinition],
    compose_definitions: Mapping[str, ComposeDefinition],
) -> None:
    """Raise :class:`ValueError` if *compose* (or any reachable
    sub-COMPOSE / sub-GADGET) carries a CONDITIONAL frame correction.

    ``@REPROPAGATE`` recomputes propagation matrices from circuit flow
    on the inlined body.  Any ``CONDITIONAL rec[-k]`` (COMPOSE-level
    :class:`ConditionalCorrection`) or ``CONDITIONAL R<j>`` (GADGET-
    level :class:`ConditionalStatement`) is a readout-conditioned frame
    flip that lives in ``logical_correction`` — mixing it with
    circuit-flow re-derivation has unclear semantics: the CONDITIONAL's
    frame flip cannot be reconstructed from the flat inlined body's
    Heisenberg propagation alone.

    Rather than silently drop or fragile-inject those contributions,
    reject the combination up front and direct the user to the plain
    COMPOSE + CONDITIONAL idiom (where the correction is preserved
    verbatim in the merged ``logical_correction`` and evaluated at
    runtime via ``residual ^= lc · readouts``).
    """
    visited: set[str] = set()

    def _reject_in_gadget(gadget: GadgetDefinition) -> None:
        for stmt in flatten_body(list(gadget.body)):
            if isinstance(stmt, ConditionalStatement):
                raise ValueError(
                    f"COMPOSE {compose.name!r} @REPROPAGATE: sub-GADGET "
                    f"{gadget.name!r} contains a CONDITIONAL frame "
                    f"correction, which @REPROPAGATE cannot re-derive "
                    f"from circuit flow. Either drop @REPROPAGATE and "
                    f"rely on merge-based composition, or move the "
                    f"CONDITIONAL out of {gadget.name!r} into a plain "
                    f"(non-@REPROPAGATE) COMPOSE that wraps it."
                )

    def _reject_in_compose(sub: ComposeDefinition, is_root: bool) -> None:
        if sub.name in visited:
            return
        visited.add(sub.name)
        for stmt in flatten_body(list(sub.body)):
            if isinstance(stmt, ConditionalCorrection):
                where = "its own body" if is_root else f"sub-COMPOSE {sub.name!r}"
                raise ValueError(
                    f"COMPOSE {compose.name!r} @REPROPAGATE: {where} "
                    f"contains a CONDITIONAL frame correction, which "
                    f"@REPROPAGATE cannot re-derive from circuit flow. "
                    f"Either drop @REPROPAGATE and rely on merge-based "
                    f"composition, or restructure to keep CONDITIONAL "
                    f"statements outside any @REPROPAGATE compose."
                )
            if isinstance(stmt, GadgetApplication):
                name = stmt.gadget_name
            elif isinstance(stmt, Instruction):
                name = stmt.name
            else:
                continue
            if name in gadget_definitions:
                _reject_in_gadget(gadget_definitions[name])
            elif name in compose_definitions:
                _reject_in_compose(compose_definitions[name], is_root=False)

    _reject_in_compose(compose, is_root=True)


# ===================================================================
# Composite ACTION: whole-circuit synthesis with merged checks and readouts
# ===================================================================


def _first_descendant(
    compose: ComposeDefinition,
    gadget_definitions: Mapping[str, GadgetDefinition],
    compose_definitions: Mapping[str, ComposeDefinition],
    matches: Callable[[GadgetDefinition | ComposeDefinition], bool],
) -> str | None:
    """Describe the first applied GADGET or COMPOSE, at any depth, that *matches*."""
    visited: set[str] = set()
    known_names = set(gadget_definitions) | set(compose_definitions)

    def visit(sub: ComposeDefinition) -> str | None:
        if sub.name in visited:
            return None
        visited.add(sub.name)  # pytestmut: skip[stmt.call_remove] -- compositions cannot be cyclic, so revisiting only repeats a search with the same result
        for name, _, _ in _flatten_compose_apps_with_bindings(sub.body, known_names):
            if name in gadget_definitions:
                if matches(gadget_definitions[name]):
                    return f"GADGET {name!r}"
            elif name in compose_definitions:
                child = compose_definitions[name]
                if matches(child):
                    return f"COMPOSE {name!r}"
                source = visit(child)
                if source is not None:
                    return source
        return None

    return visit(compose)


def _declared_noise_source(
    compose: ComposeDefinition,
    gadget_definitions: Mapping[str, GadgetDefinition],
    compose_definitions: Mapping[str, ComposeDefinition],
) -> str | None:
    """Find an abstract fault model whose physical measurement deltas are unknown."""
    return _first_descendant(
        compose,
        gadget_definitions,
        compose_definitions,
        lambda definition: isinstance(definition, GadgetDefinition)
        and any(
            isinstance(statement, (ErrorStatement, LossStatement))
            for statement in flatten_body(definition.body)
        ),
    )


def compose_to_synthetic_gadget(
    compose: ComposeDefinition,
    gadget_definitions: Mapping[str, GadgetDefinition],
    compose_definitions: Mapping[str, ComposeDefinition],
    codes: Mapping[str, CodeDefinition],
) -> GadgetDefinition:
    """Inline a COMPOSE body into a flat synthetic ``GadgetDefinition``.

    The synthetic gadget has the same name as *compose*; its body is
    ``input_ports + circuit + output_ports`` produced by
    :func:`expand_compose_circuit`. Both simulation and decode instruction
    views are retained; consumers select their view with ``flatten_body``.
    ``@PRIVATE`` and ``@METADATA`` are preserved, as is the COMPOSE ACTION;
    callers re-attach ``@GTYPE`` / ``@CHECKS`` as needed.

    Used by the ``@REPROPAGATE`` build/annotate path (see
    :func:`_build_repropagated_compose`), which requires the body to be
    free of any CONDITIONAL frame correction.
    :func:`_reject_conditionals_under_repropagate` runs first at the
    ``@REPROPAGATE`` dispatch site to enforce that invariant, so no
    ``ConditionalStatement`` reconstruction is needed here.

    An outer ACTION is authoritative for the composite channel. Child frame
    choices are not pinned during whole-circuit synthesis. Physical operations,
    preselection and the complete ordered readout stream remain in the body.
    This function only inlines source declarations; call
    :func:`bind_composed_readouts` with the resolved readout equations before
    ACTION synthesis or annotation.
    """
    known_names = set(gadget_definitions) | set(compose_definitions)
    input_ports, circuit, output_ports = expand_compose_circuit(
        compose,
        gadget_definitions,
        compose_definitions,
        known_names,
        codes,
    )
    body: list = [*input_ports, *circuit, *output_ports]
    return GadgetDefinition(
        name=compose.name,
        body=body,
        decorators=[decorator for decorator in compose.decorators if decorator.name in {"PRIVATE"} | METADATA_DECORATORS],
        source_file=compose.source_file,
        source_line=compose.source_line,
        action=compose.action,
    )


def bind_composed_readouts(
    synthetic: GadgetDefinition,
    codes: Mapping[str, CodeDefinition],
    *,
    readouts: Sequence[pb.GadgetType.Readout],
    readout_propagation: util_pb.BitMatrix,
) -> None:
    """Bind resolved readout equations in place, retaining order and decorators.

    Supply the merged equations for ACTION synthesis or the final compiled
    equations for annotation. These include inherited frame terms absent from
    the inlined source declarations.
    """
    from deq.transpiler.jit_noise_builder import resolved_readout_statements

    resolved_readouts = resolved_readout_statements(
        synthetic,
        dict(codes),
        readouts,
        readout_propagation,
    )
    readout_index = 0
    for body_index, statement in enumerate(synthetic.body):
        if not isinstance(statement, ReadoutStatement):
            continue
        if readout_index >= len(readouts):
            raise ValueError(
                f"COMPOSE {synthetic.name!r}: inconsistent child readout count"
            )
        resolved = resolved_readouts[readout_index]
        resolved.decorators = list(statement.decorators)
        synthetic.body[body_index] = resolved
        readout_index += 1
    if readout_index != len(readouts):
        raise ValueError(
            f"COMPOSE {synthetic.name!r}: inconsistent child readout count"
        )


def _build_repropagated_compose(
    compose: ComposeDefinition,
    *,
    gtype: int,
    gadget_definitions: Mapping[str, GadgetDefinition],
    compose_definitions: Mapping[str, ComposeDefinition],
    jit_gadget_artifacts_by_name: Mapping[str, "JitGadgetArtifacts"],
    codes: Mapping[str, CodeDefinition],
    ptype_of_code: Mapping[str, int],
    port_types: list[jit_pb.JitPortType],
    library_has_loss: bool,
    loss_model: "LossModel",
) -> "JitGadgetArtifacts":
    """Build a JitGadgetType for an ``@REPROPAGATE`` COMPOSE.

    Routes the COMPOSE through *both* pipelines and combines them:

    * The merge() / Rust JIT compiler pipeline produces the
      *structural* output: measurements, finished/unfinished checks,
      and readouts.  These reflect the sub-gadget composition
      (e.g. round-to-round comparison checks across repeated syndrome
      extraction) and must be preserved — otherwise users who add
      ``@REPROPAGATE`` silently lose the check basis their sub-gadgets
      define.
    * The flat-circuit pipeline (inlining the body into a synthetic
      :class:`GadgetDefinition` and running
    :func:`_build_jit_gadget_type`) produces the *propagation*
      output: ``correction_propagation``, ``physical_correction``,
      ``logical_correction``, and the noise-derived ``ERROR`` rows.
      These come from circuit-flow analysis on the inlined body and
      cover conditional logical corrections that matrix composition
      cannot represent (the teleportation case).

    The merge-derived check basis is fed into ``_build_jit_gadget_type``
    via its ``check_override`` parameter so the propagation/error
    derivation references the *same* check indices the merge pipeline
    produces.  This keeps everything self-consistent.

    Note: a deferred import is used to avoid a circular dependency
    between this module and ``jit_library_builder``.
    """
    from deq.transpiler.jit_library_builder import (  # local import: cycle
        _build_jit_gadget_type,
    )

    _reject_conditionals_under_repropagate(
        compose, gadget_definitions, compose_definitions
    )

    merge_artifacts = _build_merge_compose(
        compose,
        gtype=gtype,
        gadget_definitions=gadget_definitions,
        compose_definitions=compose_definitions,
        jit_gadget_artifacts_by_name=jit_gadget_artifacts_by_name,
        codes=codes,
        ptype_of_code=ptype_of_code,
        port_types=port_types,
        library_has_loss=library_has_loss,
    )
    merge_jt = merge_artifacts.jit_type
    synthetic = compose_to_synthetic_gadget(
        compose, gadget_definitions, compose_definitions, codes
    )
    finished, unfinished = _check_basis_from_jit_gadget_type(merge_jt, synthetic, codes)
    return _build_jit_gadget_type(
        synthetic,
        gtype,
        dict(ptype_of_code),
        dict(codes),
        library_has_loss=library_has_loss,
        loss_model=loss_model,
        check_override=(finished, unfinished),
    )


def _build_action_compose(
    compose: ComposeDefinition,
    *,
    gtype: int,
    gadget_definitions: Mapping[str, GadgetDefinition],
    compose_definitions: Mapping[str, ComposeDefinition],
    jit_gadget_artifacts_by_name: Mapping[str, "JitGadgetArtifacts"],
    codes: Mapping[str, CodeDefinition],
    ptype_of_code: Mapping[str, int],
    port_types: list[jit_pb.JitPortType],
    library_has_loss: bool,
    loss_model: "LossModel",
) -> "JitGadgetArtifacts":
    """Build a JitGadgetType satisfying a composite ACTION.

    Like :func:`_build_repropagated_compose`, the merge() pipeline supplies the
    measurements, check basis and readouts, and the inlined circuit supplies the
    propagation matrices and ERROR rows against that check basis. The merged
    readout equations are bound into the inlined body first, so
    ``READOUT AUTO`` and inherited frame terms survive, and the outer ACTION
    then fixes the composite frames (see
    :func:`deq.transpiler.actions.validation.synthesize_action`). Child frame
    declarations (VIRTUAL, CONDITIONAL, PROPAGATE) are not inlined.

    A sub-GADGET with declared ERROR or LOSS rows has no physical fault sites
    to reproject. Its merged error model is kept only if the ACTION leaves the
    linear part of every propagation matrix unchanged; otherwise the
    composition is rejected.
    """
    from deq.transpiler.jit_library_builder import (  # local import: cycle
        ErrorOrigin,
        JitGadgetArtifacts,
        _build_jit_gadget_type,
    )

    declared_source = _declared_noise_source(
        compose, gadget_definitions, compose_definitions
    )
    merge_artifacts = _build_merge_compose(
        compose,
        gtype=gtype,
        gadget_definitions=gadget_definitions,
        compose_definitions=compose_definitions,
        jit_gadget_artifacts_by_name=jit_gadget_artifacts_by_name,
        codes=codes,
        ptype_of_code=ptype_of_code,
        port_types=port_types,
        library_has_loss=library_has_loss,
    )
    merge_jt = merge_artifacts.jit_type
    synthetic = compose_to_synthetic_gadget(
        compose,
        gadget_definitions,
        compose_definitions,
        codes,
    )
    bind_composed_readouts(
        synthetic,
        codes,
        readouts=merge_jt.base.readouts,
        readout_propagation=merge_jt.base.readout_propagation,
    )
    finished, unfinished = _check_basis_from_jit_gadget_type(merge_jt, synthetic, codes)
    artifacts = _build_jit_gadget_type(
        synthetic,
        gtype,
        dict(ptype_of_code),
        dict(codes),
        library_has_loss=library_has_loss and declared_source is None,
        loss_model=loss_model,
        check_override=(finished, unfinished),
    )
    if len(artifacts.jit_type.base.readouts) != len(merge_jt.base.readouts):
        raise ValueError(
            f"COMPOSE {compose.name!r} ACTION changed the number of child readouts"
        )
    for kind in ("finished_checks", "unfinished_checks"):
        for source, target in zip(
            getattr(merge_jt, kind), getattr(artifacts.jit_type, kind), strict=True  # pytestmut: skip[bool.literal] -- check_override copies the merged check basis, so both lists have equal length
        ):
            if source.base.HasField("metadata"):
                target.base.metadata.CopyFrom(source.base.metadata)
    if declared_source is not None:
        fields = (
            "correction_propagation",
            "physical_correction",
            "logical_correction",
            "readout_propagation",
        )
        for field in fields:
            original = getattr(merge_jt.base, field)
            derived = getattr(artifacts.jit_type.base, field)
            affine = field in ("correction_propagation", "readout_propagation")
            original_linear = {
                (row, column)
                for row, column in zip(original.i, original.j)
                if not affine or column != original.cols - 1
            }
            derived_linear = {
                (row, column)
                for row, column in zip(derived.i, derived.j)
                if not affine or column != derived.cols - 1
            }
            if original_linear != derived_linear:
                raise ValueError(
                    f"COMPOSE {compose.name!r} ACTION: sub-{declared_source} "
                    "has declared ERROR or LOSS metadata, but the new propagation "
                    "requires physical fault-site information to reproject it. "
                    "Use circuit-level noise, or plain COMPOSE to preserve the model."
                )
        preserved = jit_pb.JitGadgetType()
        preserved.CopyFrom(merge_jt)
        for field in fields:
            getattr(preserved.base, field).CopyFrom(
                getattr(artifacts.jit_type.base, field)
            )
        body_end = len(flatten_body(synthetic.body))
        return JitGadgetArtifacts(
            jit_type=preserved,
            appended_error_origins=tuple(
                ErrorOrigin(body_end, index) for index in range(len(preserved.errors))
            ),
            source_loss_body_boundaries=(body_end,)
            * len(preserved.base.loss_model.losses),
        )
    return artifacts


def transpile_compose_jit_gadget_type(
    compose: ComposeDefinition,
    *,
    gtype: int,
    gadget_definitions: Mapping[str, GadgetDefinition],
    compose_definitions: Mapping[str, ComposeDefinition],
    jit_gadget_artifacts_by_name: Mapping[str, "JitGadgetArtifacts"],
    codes: Mapping[str, CodeDefinition],
    ptype_of_code: Mapping[str, int],
    port_types: list[jit_pb.JitPortType],
    library_has_loss: bool,
    loss_model: "LossModel",
) -> "JitGadgetArtifacts":
    """Transpile a composed gadget and retain annotation provenance."""
    validate_compose(
        compose,
        gadget_definitions=gadget_definitions,
        compose_definitions=compose_definitions,
    )
    if compose.action is not None:
        return _build_action_compose(
            compose,
            gtype=gtype,
            gadget_definitions=gadget_definitions,
            compose_definitions=compose_definitions,
            jit_gadget_artifacts_by_name=jit_gadget_artifacts_by_name,
            codes=codes,
            ptype_of_code=ptype_of_code,
            port_types=port_types,
            library_has_loss=library_has_loss,
            loss_model=loss_model,
        )
    if has_repropagate(compose):
        return _build_repropagated_compose(
            compose,
            gtype=gtype,
            gadget_definitions=gadget_definitions,
            compose_definitions=compose_definitions,
            jit_gadget_artifacts_by_name=jit_gadget_artifacts_by_name,
            codes=codes,
            ptype_of_code=ptype_of_code,
            port_types=port_types,
            library_has_loss=library_has_loss,
            loss_model=loss_model,
        )

    return _build_merge_compose(
        compose,
        gtype=gtype,
        gadget_definitions=gadget_definitions,
        compose_definitions=compose_definitions,
        jit_gadget_artifacts_by_name=jit_gadget_artifacts_by_name,
        codes=codes,
        ptype_of_code=ptype_of_code,
        port_types=port_types,
        library_has_loss=library_has_loss,
    )


def _check_basis_from_jit_gadget_type(
    jt: jit_pb.JitGadgetType,
    synthetic: GadgetDefinition,
    codes: Mapping[str, CodeDefinition],
) -> tuple[list[tuple[frozenset[int], bool]], list[tuple[frozenset[int], bool]]]:
    """Recover the ``(members, parity)`` check basis from a JitGadgetType.

    Inverts the encoding done by ``_build_jit_gadget_type._build_check``:
    converts each :class:`JitGadgetType.Check`'s ``PresentMeasurement``
    list back into a ``frozenset`` of global measurement indices, and
    re-adds the implicit output-virtual index for each unfinished check.

    The global indexing matches what ``resolve_gadget_checks`` returns
    for *synthetic*: ``[input-virtual | internal | output-virtual]`` in
    that order, with input-virtual measurements grouped per input port.
    """
    input_ports = synthetic.input_ports
    output_ports = synthetic.output_ports
    input_stab_counts = [len(codes[p.code_name].stabilizers) for p in input_ports]
    iv_count = sum(input_stab_counts)
    internal_count = len(jt.base.measurements)
    ov_start = iv_count + internal_count
    num_ov = sum(len(codes[p.code_name].stabilizers) for p in output_ports)

    def members_of(check: jit_pb.JitGadgetType.Check) -> set[int]:
        members: set[int] = set()
        for m in check.measurements:
            if m.HasField("input_port"):
                global_idx = (
                    sum(input_stab_counts[: m.input_port]) + m.measurement_index
                )
            else:
                global_idx = iv_count + m.measurement_index
            members.add(global_idx)
        return members

    finished: list[tuple[frozenset[int], bool]] = [
        (frozenset(members_of(c)), bool(c.base.naturally_flipped))
        for c in jt.finished_checks
    ]
    unfinished: list[tuple[frozenset[int], bool]] = []
    for k, c in enumerate(jt.unfinished_checks):
        if k >= num_ov:
            raise ValueError(
                f"merge() produced more unfinished checks ({len(jt.unfinished_checks)}) "
                f"than the synthetic gadget has output-virtual measurements ({num_ov})"
            )
        members = members_of(c)
        members.add(ov_start + k)
        unfinished.append((frozenset(members), bool(c.base.naturally_flipped)))
    return finished, unfinished


def _build_merge_compose(
    compose: ComposeDefinition,
    *,
    gtype: int,
    gadget_definitions: Mapping[str, GadgetDefinition],
    compose_definitions: Mapping[str, ComposeDefinition],
    jit_gadget_artifacts_by_name: Mapping[str, "JitGadgetArtifacts"],
    codes: Mapping[str, CodeDefinition],
    ptype_of_code: Mapping[str, int],
    port_types: list[jit_pb.JitPortType],
    library_has_loss: bool = True,
) -> "JitGadgetArtifacts":
    """Build composed JIT artifacts using mock gadgets + JIT compiler + merge.

    1. Expand the COMPOSE body and validate port-type compatibility
       and dangling outputs.
    2. Construct mock boundary gadgets to close off dangling ports.
    3. Run the Rust JIT compiler to produce a complete Library.
    4. Call ``merge()`` on only the real gadgets (excluding mocks).
    5. Convert the ``MergedGadget`` and remapped source provenance to artifacts.

    The caller is expected to have already run :func:`validate_compose`.
    """
    inputs, outputs, items = validated_compose_body(
        compose,
        gadget_definitions=gadget_definitions,
        compose_definitions=compose_definitions,
    )
    apps = [it for it in items if isinstance(it, GadgetApplication)]

    in_ptypes = [ptype_of_code[p.code_name] for p in inputs]
    in_stabs = [len(codes[p.code_name].stabilizers) for p in inputs]
    in_obs = [num_frame_columns(codes[p.code_name]) for p in inputs]

    sub_jits = [
        jit_gadget_artifacts_by_name[app.gadget_name].jit_type for app in apps
    ]
    mock_base = max((jt.base.gtype for jt in sub_jits), default=0) + 100
    out_mock_gt = mock_base + len(inputs)

    # The output mock consumes every wire declared as a COMPOSE OUTPUT.
    # Without this, dangling sub-gadget output ports cause the JIT
    # compiler to block forever waiting for a downstream consumer.
    # Driving the mock from the declared OUTPUT list (rather than from
    # the last sub-gadget's outputs) is what makes "fan-out" patterns —
    # multiple parallel sub-gadgets each contributing a final wire —
    # work; using the last sub-gadget alone would leave earlier
    # sub-gadgets' wires dangling.
    output_wires: list[tuple[int, str]] = []
    for out in outputs:
        for wire in out.qubit_indices:
            output_wires.append((wire, out.code_name))
    out_ptypes = [ptype_of_code[code] for _, code in output_wires]
    out_stabs = [len(codes[code].stabilizers) for _, code in output_wires]
    out_obs = sum(num_frame_columns(codes[code]) for _, code in output_wires)

    gt_map: dict[int, jit_pb.JitGadgetType] = {}
    for jt in sub_jits:
        gt_map[jt.base.gtype] = jt

    has_input_mock = bool(inputs)

    # Use one input mock per compose input port so that each has a unique
    # gid.  This avoids a merge-function limitation where multiple merge
    # input ports sharing the same peer_gid causes incorrect per-port
    # measurement indices.
    if has_input_mock:
        for i, (pt, sc, obs) in enumerate(zip(in_ptypes, in_stabs, in_obs)):
            mock_gt = mock_base + i
            gt_map[mock_gt] = _mk_input_mock(mock_gt, [pt], [sc], obs)
    output_mock = _mk_output_mock(out_mock_gt, out_ptypes, out_stabs, out_obs)
    gt_map[out_mock_gt] = output_mock

    # ── Build JIT program ────────────────────────────────────────────
    prog: list[jit_pb.JitInstruction] = []
    real_gids: set[int] = set()
    source_artifacts_by_gid: dict[int, "JitGadgetArtifacts"] = {}
    source_name_by_gid: dict[int, str] = {}
    source_body_offset_by_gid: dict[int, int] = {}
    expanded_body_offset = 0
    gid = 1

    # Track, for each logical wire, which (gid, output_port_index) last
    # wrote to it. Connectors reference this mapping instead of blindly
    # pointing at the previous gadget.
    wire_source: dict[int, tuple[int, int]] = {}  # wire → (gid, port)
    # Track which port type each wire currently carries (so we can build
    # the identity-gadget modifier for a ConditionalCorrection).
    wire_ptype: dict[int, int] = {}
    # Track logical readout history for resolving ``rec[-k]`` in
    # CONDITIONAL statements: absolute_index → (gid, local_readout_index).
    readout_history: list[tuple[int, int]] = []
    # Lazily synthesized identity gadget types, keyed by port type.
    identity_gtype_of_ptype: dict[int, int] = {}
    next_synthetic_gtype = max(gt_map, default=0) + 1

    port_types_by_ptype: dict[int, jit_pb.JitPortType] = {
        pt.base.ptype: pt for pt in port_types
    }

    if has_input_mock:
        for i, inp in enumerate(inputs):
            mock_gt = mock_base + i
            prog.append(jit_pb.JitInstruction(gadget=pb.Gadget(gtype=mock_gt, gid=gid)))
            wire_source[inp.qubit_indices[0]] = (gid, 0)
            wire_ptype[inp.qubit_indices[0]] = in_ptypes[i]
            gid += 1
    for item in items:
        if isinstance(item, ConditionalCorrection):
            wire = item.wire
            if wire not in wire_source:
                raise ValueError(
                    f"COMPOSE {compose.name!r}: {item} references wire "
                    f"{wire} which has no producer"
                )
            wire_pt = wire_ptype[wire]
            if wire_pt not in port_types_by_ptype:
                raise ValueError(
                    f"COMPOSE {compose.name!r}: {item} references wire "
                    f"{wire} whose port type {wire_pt} is unknown"
                )
            instruction, new_identity_gt, next_synthetic_gtype = (
                emit_conditional_correction_instruction(
                    conditional=item,
                    error_context=f"COMPOSE {compose.name!r}",
                    wire_ptype=wire_pt,
                    wire_source=wire_source[wire],
                    readout_history=readout_history,
                    port_types_by_ptype=port_types_by_ptype,
                    identity_gtype_of_ptype=identity_gtype_of_ptype,
                    next_synthetic_gtype=next_synthetic_gtype,
                    gid=gid,
                    include_loss_model=library_has_loss,
                )
            )
            if new_identity_gt is not None:
                gt_map[new_identity_gt.base.gtype] = new_identity_gt
            prog.append(instruction)
            real_gids.add(gid)
            # Identity gadget preserves the port type, so wire_ptype[wire]
            # stays as is; only the source pointer needs updating.
            wire_source[wire] = (gid, 0)
            gid += 1
            continue

        # item is a GadgetApplication
        app = item
        source_artifacts = jit_gadget_artifacts_by_name[app.gadget_name]
        sub_jit = source_artifacts.jit_type
        in_wires = list(app.in_indices or [])
        out_wires = list(app.out_indices or [])
        connectors = []
        for wire in in_wires:
            src_gid, src_port = wire_source[wire]
            connectors.append(pb.Gadget.Connector(gid=src_gid, port=src_port))
        prog.append(
            jit_pb.JitInstruction(
                gadget=pb.Gadget(
                    gtype=sub_jit.base.gtype,
                    gid=gid,
                    connectors=connectors,
                )
            )
        )
        real_gids.add(gid)
        source_artifacts_by_gid[gid] = source_artifacts
        source_name_by_gid[gid] = app.gadget_name
        source_body_offset_by_gid[gid] = expanded_body_offset
        _, expanded_statements, _ = _expand_definition(
            app.gadget_name,
            gadget_definitions,
            compose_definitions,
            set(gadget_definitions) | set(compose_definitions),
            codes,
        )
        expanded_body_offset += len(flatten_body(expanded_statements))
        for local_r in range(len(sub_jit.base.readouts)):
            readout_history.append((gid, local_r))
        for port_idx, wire in enumerate(out_wires):
            wire_source[wire] = (gid, port_idx)
            wire_ptype[wire] = sub_jit.base.outputs[port_idx].ptype
        gid += 1
    # The output mock consumes one input port per declared compose
    # OUTPUT wire, each connected to whichever sub-gadget last wrote
    # that wire.  This handles fan-out (multiple sub-gadgets each
    # producing one final wire) as well as the linear case.
    connectors_out = [
        pb.Gadget.Connector(gid=wire_source[wire][0], port=wire_source[wire][1])
        for wire, _ in output_wires
    ]
    prog.append(
        jit_pb.JitInstruction(
            gadget=pb.Gadget(gtype=out_mock_gt, gid=gid, connectors=connectors_out)
        )
    )

    jit_lib = jit_pb.JitLibrary(
        gadget_types=list(gt_map.values()), port_types=list(port_types), program=prog
    )

    # ── JIT compile → merge real gadgets ─────────────────────────────
    deq_bin = static_jit_compiler(jit_lib)
    del jit_lib
    from deq.spec.common import ErrorIndex
    from deq.spec.program_validator import ExpandedProgram
    from deq.transpiler.jit_library_builder import ErrorOrigin, JitGadgetArtifacts

    expanded_program = ExpandedProgram.from_library(deq_bin)
    merged = merge(deq_bin, real_gids, program=expanded_program)
    del deq_bin

    primary_eid_by_gid: dict[int, int] = {}
    for eid in sorted(
        expanded_program.error_models,
        key=lambda index: expanded_program.error_model_instantiation_order[index],
    ):
        error_model = expanded_program.error_models[eid]
        owner_gid = expanded_program.check_models[error_model.cid].gid
        primary_eid_by_gid.setdefault(owner_gid, eid)
    del expanded_program

    noise_error_origins: list[ErrorOrigin] = []
    declared_error_origins: list[ErrorOrigin] = []
    appended_error_origins: list[ErrorOrigin] = []
    source_loss_body_boundaries: list[int] = []
    for source_gid, source_artifacts in source_artifacts_by_gid.items():
        eid = primary_eid_by_gid.get(source_gid)
        source_name = source_name_by_gid[source_gid]
        source_body: list[GadgetStatement] | None = None
        if source_name in gadget_definitions:
            source_body = flatten_body(list(gadget_definitions[source_name].body))
        elif source_name in compose_definitions and (
            has_repropagate(compose_definitions[source_name])
            or compose_definitions[source_name].action is not None
        ):
            synthetic = compose_to_synthetic_gadget(
                compose_definitions[source_name],
                gadget_definitions,
                compose_definitions,
                codes,
            )
            source_body = flatten_body(list(synthetic.body))

        compact_position_by_body_index: dict[int, int] | None = None
        compact_boundary_by_body_index: dict[int, int] | None = None
        if source_body is not None:
            included_positions = [
                body_index
                for body_index, statement in enumerate(source_body)
                if isinstance(
                    statement,
                    (Instruction, ReadoutStatement, PreselectStatement),
                )
            ]
            compact_position_by_body_index = {
                body_index: compact_position
                for compact_position, body_index in enumerate(included_positions)
            }
            included = set(included_positions)
            compact_boundary_by_body_index = {}
            compact_boundary = 0
            for body_index in range(len(source_body) + 1):
                compact_boundary_by_body_index[body_index] = compact_boundary
                if body_index in included:
                    compact_boundary += 1

        def merged_error_index(error_index: int) -> int | None:
            if eid is None:
                return None
            merged_index = merged.error_map.atob.get(
                ErrorIndex(eid=eid, error_index=error_index)
            )
            return None if merged_index is None else merged_index.error_index

        def merged_boundary(body_index: int) -> int:
            local_boundary = (
                compact_boundary_by_body_index[body_index]
                if compact_boundary_by_body_index is not None
                else body_index
            )
            return source_body_offset_by_gid[source_gid] + local_boundary

        source_loss_body_boundaries.extend(
            merged_boundary(boundary)
            for boundary in source_artifacts.source_loss_body_boundaries
        )
        for origin in source_artifacts.noise_error_origins:
            mapped_error = merged_error_index(origin.error_index)
            if mapped_error is None:
                continue
            local_body_index = (
                compact_position_by_body_index[origin.body_index]
                if compact_position_by_body_index is not None
                else origin.body_index
            )
            noise_error_origins.append(
                ErrorOrigin(
                    body_index=source_body_offset_by_gid[source_gid] + local_body_index,
                    error_index=mapped_error,
                )
            )
        for origin in source_artifacts.declared_error_origins:
            mapped_error = merged_error_index(origin.error_index)
            if mapped_error is not None:
                declared_error_origins.append(
                    ErrorOrigin(
                        body_index=merged_boundary(origin.body_index),
                        error_index=mapped_error,
                    )
                )
        for origin in source_artifacts.appended_error_origins:
            mapped_error = merged_error_index(origin.error_index)
            if mapped_error is not None:
                appended_error_origins.append(
                    ErrorOrigin(
                        body_index=merged_boundary(origin.body_index),
                        error_index=mapped_error,
                    )
                )
    noise_error_origins.sort(key=lambda origin: origin.error_index)
    declared_error_origins.sort(key=lambda origin: origin.error_index)
    appended_error_origins.sort(key=lambda origin: origin.error_index)

    jit_type = merged.to_jit_gadget_type(gtype=gtype, name=compose.name)
    jit_type.base.metadata.update(metadata_from(compose.decorators))
    for source, target in zip(compose.input_ports, jit_type.base.inputs, strict=True):
        target.metadata.update(metadata_from(source.decorators))
    for source_output, target_output in zip(compose.output_ports, jit_type.base.outputs, strict=True):  # pytestmut: skip[bool.literal] -- compose output cardinality is validated before metadata projection
        target_output.metadata.update(metadata_from(source_output.decorators))
    ordered_origin_indices = [
        error_index
        for _, _, error_index in sorted(
            [
                (origin.body_index, 1, origin.error_index)
                for origin in noise_error_origins
            ]
            + [
                (origin.body_index, 0, origin.error_index)
                for origin in (*declared_error_origins, *appended_error_origins)
            ]
        )
    ]
    if ordered_origin_indices != list(range(len(jit_type.errors))):
        raise AssertionError(
            f"COMPOSE {compose.name!r} error provenance is incomplete or "
            f"non-monotonic: got {ordered_origin_indices}, expected "
            f"{list(range(len(jit_type.errors)))}"
        )

    return JitGadgetArtifacts(
        jit_type=jit_type,
        noise_error_origins=tuple(noise_error_origins),
        declared_error_origins=tuple(declared_error_origins),
        appended_error_origins=tuple(appended_error_origins),
        source_loss_body_boundaries=tuple(source_loss_body_boundaries),
    )


# ===================================================================
# Mock gadget builders for JIT compose
# ===================================================================


def _mk_input_mock(
    gtype: int,
    out_ptypes: list[int],
    stab_counts: list[int],
    n_obs: int,
) -> jit_pb.JitGadgetType:
    n = sum(stab_counts)
    return jit_pb.JitGadgetType(
        base=pb.GadgetType(
            gtype=gtype,
            name="__input_mock__",
            measurements=[pb.GadgetType.Measurement()] * n,
            outputs=[pb.GadgetType.Port(ptype=pt) for pt in out_ptypes],
            correction_propagation=util_pb.BitMatrix(rows=n_obs, cols=1),
            readout_propagation=util_pb.BitMatrix(cols=1),
            logical_correction=util_pb.BitMatrix(rows=n_obs),
            physical_correction=util_pb.BitMatrix(rows=n_obs, cols=n),
        ),
        unfinished_checks=[
            jit_pb.JitGadgetType.Check(
                base=pb.CheckModelType.Check(),
                measurements=[
                    jit_pb.JitGadgetType.PresentMeasurement(measurement_index=i)
                ],
            )
            for i in range(n)
        ],
    )


def _mk_output_mock(
    gtype: int,
    in_ptypes: list[int],
    stab_counts: list[int],
    n_obs: int,
) -> jit_pb.JitGadgetType:
    n = sum(stab_counts)
    fin = []
    c = 0
    for pi, ns in enumerate(stab_counts):
        for s in range(ns):
            fin.append(
                jit_pb.JitGadgetType.Check(
                    base=pb.CheckModelType.Check(),
                    measurements=[
                        jit_pb.JitGadgetType.PresentMeasurement(
                            input_port=pi, measurement_index=s
                        ),
                        jit_pb.JitGadgetType.PresentMeasurement(measurement_index=c),
                    ],
                )
            )
            c += 1
    return jit_pb.JitGadgetType(
        base=pb.GadgetType(
            gtype=gtype,
            name="__output_mock__",
            measurements=[pb.GadgetType.Measurement()] * n,
            inputs=[pb.GadgetType.Port(ptype=pt) for pt in in_ptypes],
            correction_propagation=util_pb.BitMatrix(cols=n_obs + 1),
            readout_propagation=util_pb.BitMatrix(cols=n_obs + 1),
            logical_correction=util_pb.BitMatrix(),
            physical_correction=util_pb.BitMatrix(cols=n),
        ),
        finished_checks=fin,
    )


def mk_identity_gadget_type(
    gtype: int,
    ptype: int,
    n_obs: int,
    stab_count: int,
    physical_qubit_count: int,
    *,
    include_loss_model: bool = False,
) -> jit_pb.JitGadgetType:
    """Build a ``JitGadgetType`` for a measurement-free identity gadget.

    The identity gadget has a single INPUT port and a single OUTPUT
    port, both of type ``ptype``.  Its ``correction_propagation`` is
    the identity matrix on the port observables (with a zero affine
    column), so the wire frame passes through unchanged.  Other
    propagation matrices are empty.

    It is used as a placeholder host for
    :class:`pb.GadgetModifier.remote_conditional_correction` modifiers
    derived from ``CONDITIONAL`` statements inside ``COMPOSE`` or
    ``PROGRAM`` bodies.  Because the gadget is inserted into the JIT
    program *after* the gadget whose readout it conditions on, the
    program validator's ordering constraint is naturally satisfied.

    The ``stab_count`` output stabilizers each become an unfinished
    check linking the matching input-virtual stabilizer to the implicit
    output-virtual stabilizer — bridging stabilizer measurements across
    the gadget so the JIT compiler can chain them with downstream
    consumers.
    """
    identity_cp = util_pb.BitMatrix(
        rows=n_obs,
        cols=n_obs + 1,
        i=list(range(n_obs)),
        j=list(range(n_obs)),
    )
    base = pb.GadgetType(
        gtype=gtype,
        name=f"__identity_pt{ptype}__",
        measurements=[],
        inputs=[pb.GadgetType.Port(ptype=ptype)],
        outputs=[pb.GadgetType.Port(ptype=ptype)],
        correction_propagation=identity_cp,
        readout_propagation=util_pb.BitMatrix(cols=n_obs + 1),
        logical_correction=util_pb.BitMatrix(rows=n_obs),
        physical_correction=util_pb.BitMatrix(rows=n_obs),
    )
    if include_loss_model:
        base.loss_model.input_losses.extend(
            pb.GadgetType.LossModel.InputLoss(child_output_qubits=[qubit])
            for qubit in range(physical_qubit_count)
        )
    return jit_pb.JitGadgetType(
        base=base,
        unfinished_checks=[
            jit_pb.JitGadgetType.Check(
                base=pb.CheckModelType.Check(),
                measurements=[
                    jit_pb.JitGadgetType.PresentMeasurement(
                        input_port=0, measurement_index=s
                    )
                ],
            )
            for s in range(stab_count)
        ],
    )


def _single_column_bitmatrix(
    rows: int, flipped_rows: Sequence[int]
) -> util_pb.BitMatrix:
    """Build a 1-column ``BitMatrix`` that flips the given rows.

    Used for the ``correction`` field of
    :class:`pb.RemoteConditionalCorrection` modifiers, whose layout is
    always a single column (the modifier is conditioned on a single
    readout bit).
    """
    flipped_list = list(flipped_rows)
    return util_pb.BitMatrix(
        rows=rows,
        cols=1,
        i=flipped_list,
        j=[0] * len(flipped_list),
    )


def emit_conditional_correction_instruction(
    *,
    conditional: ConditionalCorrection,
    error_context: str,
    wire_ptype: int,
    wire_source: tuple[int, int],
    readout_history: Sequence[tuple[int, int]],
    port_types_by_ptype: Mapping[int, jit_pb.JitPortType],
    identity_gtype_of_ptype: dict[int, int],
    next_synthetic_gtype: int,
    gid: int,
    include_loss_model: bool = False,
) -> tuple[jit_pb.JitInstruction, jit_pb.JitGadgetType | None, int]:
    """Build the JIT instruction realising one ``CONDITIONAL`` statement.

    The instruction is a synthesised identity gadget that consumes the
    wire from its current producer (``wire_source``) and re-emits it
    with a :class:`pb.RemoteConditionalCorrection` modifier conditioned
    on ``readout_history[-conditional.readout_offset]``.

    Returns a triple:

    * the new :class:`jit_pb.JitInstruction` (caller appends it to its
      own program stream and bumps its own ``gid`` counter);
    * a newly created :class:`jit_pb.JitGadgetType` to register in the
      library, or ``None`` if the cache (``identity_gtype_of_ptype``)
      already contained an identity gadget for this port type;
    * the updated ``next_synthetic_gtype`` counter.

    Mutates ``identity_gtype_of_ptype`` (registering the gtype on first
    use of each port type).
    """
    from deq.transpiler.jit_library_builder import pauli_to_observable_flips

    if conditional.readout_offset < 1:
        raise ValueError(
            f"{error_context}: {conditional} requires k >= 1 in "
            f"rec[-k]; got rec[-{conditional.readout_offset}]"
        )
    if conditional.readout_offset > len(readout_history):
        raise ValueError(
            f"{error_context}: {conditional} references "
            f"rec[-{conditional.readout_offset}] but only "
            f"{len(readout_history)} logical readout(s) have been "
            f"produced so far"
        )

    remote_gid, remote_local_readout = readout_history[
        len(readout_history) - conditional.readout_offset
    ]

    jit_port_type = port_types_by_ptype[wire_ptype]
    n_obs = len(jit_port_type.base.observables)
    stab_count = len(jit_port_type.stabilizers)
    flip_rows = pauli_to_observable_flips(conditional.paulis, jit_port_type.k)

    newly_created: jit_pb.JitGadgetType | None = None
    if wire_ptype in identity_gtype_of_ptype:
        identity_gtype = identity_gtype_of_ptype[wire_ptype]
    else:
        identity_gtype = next_synthetic_gtype
        next_synthetic_gtype += 1
        identity_gtype_of_ptype[wire_ptype] = identity_gtype
        newly_created = mk_identity_gadget_type(
            gtype=identity_gtype,
            ptype=wire_ptype,
            n_obs=n_obs,
            stab_count=stab_count,
            physical_qubit_count=jit_port_type.n,
            include_loss_model=include_loss_model,
        )

    src_gid, src_port = wire_source
    modifier = pb.GadgetModifier(
        remote_conditional_correction=pb.RemoteConditionalCorrection(
            remote_readouts=[
                pb.RemoteConditionalCorrection.RemoteReadout(
                    gid=remote_gid,
                    readout_index=remote_local_readout,
                )
            ],
            correction=_single_column_bitmatrix(n_obs, flip_rows),
        )
    )
    instruction = jit_pb.JitInstruction(
        gadget=pb.Gadget(
            gtype=identity_gtype,
            gid=gid,
            connectors=[pb.Gadget.Connector(gid=src_gid, port=src_port)],
            modifier=modifier,
        )
    )
    return instruction, newly_created, next_synthetic_gtype
