# pylint: disable=no-member
#   no-member: protobuf generated classes do not have members detected by pylint
import os
import re
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, NamedTuple

import arguably
import deq.proto.deq_jit_pb2 as jit_pb
import deq.proto.deq_bin_pb2 as pb
from deq.compiler.jit_compiler import static_jit_compiler
from deq.spec.common import bitmatrix_from_sparse
from deq.transpiler.program_timing import (
    TIMING_METADATA_KEY, Clock, Schedule, gadget_timing, has_timing, order_program,
)
from deq.circuit.metadata import COMPILER_METADATA_KEYS, MetadataValue, has_metadata, inherited_decorators, metadata_from

if TYPE_CHECKING:
    from deqagram import CodeDefinition, DeqFile, GadgetApplication, Instruction, ProgramDefinition


@arguably.command
def transpile(
    *deq_files: str,
    #: the binary .deq.jit file to output
    out: str | None = None,
    #: name of the PROGRAM block to compile into the .deq.jit's program field;
    #: when set, also writes a sibling .stim file with the concatenated bodies
    program: str | None = None,
    #: number of parallel worker processes for GADGET type construction;
    #: defaults to: (logical CPU count - 2), minimum 1
    jobs: int = max((os.cpu_count() or 1) - 2, 1),
    #: physical loss model: "neutral-atom", "trapped-ion", "none", or a .py file
    loss_model: str = "neutral-atom",
    #: register an external check plugin from a .py file (makes the
    #: file's stem name available as a @CHECKS("name") value)
    plugin: list[str] | None = None,
    #: Mako variable definitions, each as key=value
    #: (e.g. --mako d=3 --mako p=0.01); implies --skip-mako-warning
    mako: list[str] | None = None,
    #: suppress the interactive Mako safety prompt
    skip_mako_warning: bool = False,
    #: annotate the companion ``.stim`` with ``DETECTOR`` lines derived
    #: from the canonical (manual + auto) check model, and
    #: ``OBSERVABLE_INCLUDE`` lines for exactly the readout parities named by
    #: ``ASSERT_EQ`` statements, producing a self-contained Stim circuit
    #: whose detector error model can be built directly; non-Stim passthrough
    #: instructions such as ``LOSS_ERROR`` are omitted; requires ``--program``
    detectors: bool = False,
) -> None:
    """
    Transpile .deq files into a .deq.jit library (new pipeline).

    Reads one or more ``.deq`` files (imports inlined automatically by
    the parser), merges all definitions, and produces a ``JitLibrary``
    via :func:`deq.transpiler.jit_library_builder.build_jit_library`.
    All tags are preserved; use a separate tool to strip them if needed.

    When ``--program NAME`` is given, the named ``PROGRAM`` block is
    compiled into the library's ``program`` field by linking
    ``GadgetApplication`` wires through the gadgets' input/output ports,
    and a ``.stim`` file is emitted next to ``--out`` containing the
    concatenated bodies of the gadgets in invocation order.

    That companion ``.stim`` normally carries only the physical circuit;
    the detector (``CHECK``) and observable (``READOUT``) structure lives
    in the compiled library and is consumed by deq's own runtime decoder.
    Pass ``--detectors`` to additionally annotate the ``.stim`` with
    ``DETECTOR`` lines (including manual ``@CHECKS`` detectors) and
    ``OBSERVABLE_INCLUDE`` lines for exactly the readout parities named by
    ``ASSERT_EQ`` statements, yielding a self-contained circuit for tools
    that call ``stim.Circuit.detector_error_model()``. Non-Stim passthrough
    instructions such as ``LOSS_ERROR`` are omitted from this view. Only
    asserted readout parities become observables: a program may emit readouts that
    are individually random (such as the intermediate Bell measurements of
    a teleportation), and exposing those would make Stim reject the circuit
    as having non-deterministic observables.
    """
    from deq.circuit.parser import render_and_parse_files
    from deq.transpiler.jit_library_builder import build_jit_library
    from deq.transpiler.loss import create_loss_model
    from deq.circuit.mako_support import parse_mako_vars

    if not deq_files:
        raise ValueError("at least one .deq file is required")

    if detectors and program is None:
        raise ValueError("--detectors requires --program")

    mako_vars = parse_mako_vars(mako) if mako else None

    if plugin:
        from deq.transpiler.check_plugins import register_plugin_file

        for p in plugin:
            name = register_plugin_file(p)
            print(f"Registered check plugin: {name!r} from {p}")

    merged = render_and_parse_files(
        list(deq_files), mako_defs=mako_vars, skip_mako_warning=skip_mako_warning
    )

    jit_library = build_jit_library(
        merged,
        jobs=jobs,
        loss_model=create_loss_model(loss_model),
    )

    if out is None:
        base = deq_files[0]
        if base.endswith(".deq"):
            base = base[:-4]
        out = f"{base}.deq.jit"

    assertions = jit_compile_program_to_file(
        jit_library,
        merged,
        out,
        program=program,
        include_passthrough_noise=not detectors,
    )

    if detectors:
        _annotate_stim_with_detectors(jit_library, _stim_path_for(out), assertions)


def jit_compile_program_to_file(
    jit_library: jit_pb.JitLibrary,
    merged: "DeqFile",
    out: str,
    *,
    program: str | None = None,
    include_passthrough_noise: bool = True,
) -> list[tuple[list[int], bool, str]]:
    """Compile a PROGRAM block into *jit_library* and write output files.

    Finds the named ``PROGRAM`` in *merged*, compiles it into JIT
    instructions (clearing any previous program), appends them to
    *jit_library.program*, and writes the ``.deq.jit``,
    ``.deq.jit.txt``, and companion ``.stim`` files.

    Only compiler-owned root metadata survives program selection; other root
    annotations are replaced by the selected PROGRAM's annotations.

    When *program* is ``None`` the library is written as-is (no program
    compilation, no ``.stim`` output).

    This is the public entry point for "recompile a program against an
    existing JitLibrary" — used by ``sample --jit``.

    Returns the program's ``ASSERT_EQ`` assertions as
    ``(readout_indices, expected_parity, source)`` tuples (empty when
    *program* is ``None``), so callers such as ``transpile --detectors``
    can expose exactly the asserted deterministic readout parities as Stim
    logical observables. When *include_passthrough_noise* is false,
    non-Stim extensions such as ``LOSS_ERROR`` are omitted from the
    companion circuit so upstream Stim can parse it.
    """
    from deqagram import (
        CodeDefinition,
        ComposeDefinition,
        GadgetDefinition,
        ProgramDefinition,
    )
    from deq.transpiler.jit_transpiler import flatten_body
    from deq.transpiler.jit_annotate import expand_compose_circuit

    program_def: ProgramDefinition | None = None
    assertions: list[tuple[list[int], bool, str]] = []
    if program is not None:
        for d in merged.definitions:
            if isinstance(d, ProgramDefinition) and d.name == program:
                program_def = d
                break
        if program_def is None:
            available = [
                d.name for d in merged.definitions if isinstance(d, ProgramDefinition)
            ]
            raise ValueError(
                f"no PROGRAM named {program!r} found; available: {available}"
            )
        compiled, assertions = compile_program_for_jit(
            jit_library,
            program_def,
            {d.name: d for d in merged.definitions if isinstance(d, ProgramDefinition)},
            codes={
                d.name: d for d in merged.definitions if isinstance(d, CodeDefinition)
            },
        )
        del jit_library.program[:]
        for instr, _src in compiled:
            jit_library.program.append(instr)

    with open(out, "wb") as f:
        f.write(jit_library.SerializeToString())
    with open(f"{out}.txt", "w", encoding="utf8") as f:
        f.write(str(jit_library))

    print(f"Generated JIT library: {out}")
    print(f"  Port types: {len(jit_library.port_types)}")
    print(f"  Gadget types: {len(jit_library.gadget_types)}")
    if program_def is not None:
        print(f"  Program instructions: {len(jit_library.program)}")

        gadgets_by_name: dict[str, GadgetDefinition] = {
            d.name: d for d in merged.definitions if isinstance(d, GadgetDefinition)
        }
        compose_defs: dict[str, ComposeDefinition] = {
            d.name: d for d in merged.definitions if isinstance(d, ComposeDefinition)
        }
        code_defs: dict[str, CodeDefinition] = {
            d.name: d for d in merged.definitions if isinstance(d, CodeDefinition)
        }
        # Expand each ComposeDefinition into a synthetic GadgetDefinition
        # so the stim exporter can inline its circuit body.
        known_names = set(gadgets_by_name) | set(compose_defs)
        for cname, cdef in compose_defs.items():
            in_ports, circuit_stmts, out_ports = expand_compose_circuit(
                cdef, gadgets_by_name, compose_defs, known_names, code_defs
            )
            gadgets_by_name[cname] = GadgetDefinition(
                name=cname,
                body=list(in_ports) + list(circuit_stmts) + list(out_ports),  # type: ignore[arg-type]
            )
        gtype_to_name = {gt.base.gtype: gt.base.name for gt in jit_library.gadget_types}
        stim_chunks = iter_program_stim(
            jit_library,
            gadgets_by_name,
            gtype_to_name,
            flatten_body,
            program_def,
            [src for _instr, src in compiled],
            assertions,
            include_passthrough_noise=include_passthrough_noise,
        )
        stim_out = _stim_path_for(out)
        with open(stim_out, "w", encoding="utf8") as f:
            f.writelines(stim_chunks)
        print(f"Generated stim circuit: {stim_out}")

    return assertions


class _WireProducer(NamedTuple):
    """Producer info for a wire in a PROGRAM body.

    *gid* and *port* identify which gadget output port produced the wire;
    *ptype* is that port's port type; *desc* is a human-readable string
    used in error messages (e.g. ``"step 3 (PrepareZ at line 17, output
    port 0)"``).
    """

    gid: int
    port: int
    ptype: int
    desc: str


def _stim_path_for(jit_out_path: str) -> str:
    """Derive a sibling ``.stim`` path from a ``.deq.jit`` output path."""
    base = jit_out_path
    for suffix in (".jit", ".deq"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
    return f"{base}.stim"


def _annotate_stim_with_detectors(
    jit_library: jit_pb.JitLibrary,
    stim_path: str,
    assertions: list[tuple[list[int], bool, str]],
) -> None:
    """Rewrite the companion ``.stim`` at *stim_path* in place, appending
    ``DETECTOR`` / ``OBSERVABLE_INCLUDE`` derived from *jit_library*'s
    canonical check model.

    The annotations are appended as **text**, so the existing body is
    preserved verbatim — its per-gadget header comments and any
    ``#!rhai`` directives survive.

    *jit_library* must already carry a compiled program (as produced by
    ``transpile --program``); it is compiled in memory to a ``deq.bin``
    :class:`Library` (no temporary file).  Its canonical check model gives,
    for each detector, the global measurement indices whose parity is
    deterministic noiselessly, and for each observable the indices whose
    parity gives the logical readout.  Manual ``@CHECKS("manual")`` detectors
    enter that model exactly as deq's own decoder sees them, so the exported
    Stim detectors are the same ones deq decodes against.

    Detectors are appended after the body, so a global measurement index
    ``mi`` sits at record offset ``rec[mi - num_measurements]``; the noiseless
    baseline constant is omitted, as Stim derives it on its own.

    Only the readout parities named by an ``ASSERT_EQ`` statement (passed in
    *assertions* as ``(readout_indices, expected_parity, source)`` tuples)
    are exported as ``OBSERVABLE_INCLUDE``, one per ``ASSERT_EQ`` in
    source order (the Nth ``ASSERT_EQ`` becomes observable ``N``; repeats
    are passed through as-is, not deduped).  Each observable line is
    preceded by a ``# <source>`` comment echoing the originating
    ``ASSERT_EQ`` so the exported circuit can be traced back to the
    program.  A program can produce readouts that are individually random
    — for example the intermediate Bell-basis measurements of a logical
    teleportation, where only the final corrected readout is
    deterministic.  Exporting a random readout as a Stim observable would
    make ``stim.Circuit.detector_error_model()`` reject the circuit with a
    "non-deterministic observable" error.  By deriving observables from
    ``ASSERT_EQ`` the program author explicitly designates which readout
    parities are deterministic logical observables, and takes responsibility for
    that determinism (which Stim then verifies).
    """
    from deq.spec.canonical import canonicalize
    from deq.transpiler.circuits.metadata import circuit_num_measurements

    try:
        canonical = canonicalize(static_jit_compiler(jit_library))
    except AssertionError as e:
        raise ValueError(
            "--detectors requires a closed program: every gadget must be "
            "merged into a single circuit with no external input ports and no "
            "unresolved checks. Ensure the program is a complete experiment "
            f"(e.g. prepare through measure). Underlying cause: {e}"
        ) from e
    gadget_type = canonical.gadget_type
    check_model_type = canonical.check_model_type
    num_measurements = len(gadget_type.measurements)

    with open(stim_path, encoding="utf-8") as stim_file:
        body_measurements = circuit_num_measurements(stim_file.read())
    if body_measurements != num_measurements:
        raise ValueError(
            "measurement-count mismatch between the exported Stim body "
            f"({body_measurements}) and the canonical check model "
            f"({num_measurements}); the measurement orderings are not "
            "aligned, so detector record offsets would be wrong"
        )

    # Build the annotation as text and append it to the existing ``.stim``
    # verbatim, so the body's per-gadget header comments.
    annotation_lines = [
        "",
        "# Detectors and observables appended by `deq transpile --detectors`.",
    ]
    for check in check_model_type.checks:
        targets = " ".join(
            f"rec[{rm.measurement_index - num_measurements}]"
            for rm in check.measurements
        )
        annotation_lines.append(f"DETECTOR {targets}".rstrip())

    # One OBSERVABLE_INCLUDE per ASSERT_EQ, in source order (the Nth
    # ASSERT_EQ becomes observable N).  The originating ASSERT_EQ text is
    # emitted as a preceding comment so the observable can be traced back
    # to the program that declared it.
    for observable_index, (readout_indices, _expected, source) in enumerate(assertions):
        measurement_indices: set[int] = set()
        for readout_index in readout_indices:
            measurement_indices.symmetric_difference_update(
                gadget_type.readouts[readout_index].measurement_indices
            )
        targets = " ".join(
            f"rec[{mi - num_measurements}]" for mi in sorted(measurement_indices)
        )
        annotation_lines.append(f"# {source}")
        annotation_lines.append(
            f"OBSERVABLE_INCLUDE({observable_index}) {targets}".rstrip()
        )

    with open(stim_path, "r", encoding="utf8") as f:
        original = f.read()
    with open(stim_path, "w", encoding="utf8") as f:
        f.write(original + "\n" + "\n".join(annotation_lines) + "\n")

    print(
        f"Annotated {stim_path} with detectors: "
        f"detectors={len(check_model_type.checks)} observables={len(assertions)}"
    )


def _format_application(application: object) -> str:
    """Render a ``GadgetApplication`` like the source: ``Name in [-> out]``."""
    from deqagram import GadgetApplication

    assert isinstance(application, GadgetApplication)
    parts = [application.gadget_name]
    in_idx = application.in_indices or []
    out_idx = application.out_indices or []
    if in_idx == out_idx:
        if in_idx:
            parts.append(" ".join(str(i) for i in in_idx))
    else:
        if in_idx:
            parts.append("IN(" + " ".join(str(i) for i in in_idx) + ")")
        if out_idx:
            parts.append("OUT(" + " ".join(str(i) for i in out_idx) + ")")
    return " ".join(parts)


def _format_source_line(line_no: int | None, program_def: object) -> str:
    """Render a trailing ``  (file.deq:N)`` annotation, or empty string."""
    if line_no is None:
        return ""
    source = getattr(program_def, "source_file", None)
    if source:
        return f"  ({os.path.basename(source)}:{line_no})"
    return f"  (line {line_no})"


def _is_synthesised_identity_gadget(name: str) -> bool:
    """Return ``True`` if *name* is a synthesised identity gadget
    emitted by :func:`emit_conditional_correction_instruction`.

    Such gadgets host a ``remote_conditional_correction`` modifier
    that applies a Pauli frame correction conditioned on a previous
    logical readout.  They have no source ``GadgetDefinition`` (they
    are created on the fly by the COMPOSE / PROGRAM compiler), no
    measurements, and pass each input wire's physical qubits straight
    through to the matching output port.
    """
    return name.startswith("__identity_pt") and name.endswith("__")


def _program_source_lines(
    program_def: object,
    applications: list[object],
) -> list[int | None]:
    """Map each program ``GadgetApplication`` to its source line number.

    Re-reads ``program_def.source_file``, locates the ``PROGRAM <name> {``
    block, and walks its body lines in order. Lines whose first non-
    whitespace token equals an application's gadget name are matched in
    order to the applications. If the source file is missing or the
    block can't be located, returns ``[None] * len(applications)``.
    """
    fallback: list[int | None] = [None] * len(applications)

    name = getattr(program_def, "name", None)
    source = getattr(program_def, "source_file", None)
    if not source or not name:
        return fallback
    try:
        text = open(source, encoding="utf-8").read()
    except OSError:
        return fallback

    lines = text.splitlines()
    header_re = re.compile(rf"^\s*PROGRAM\s+{re.escape(name)}\b")
    start_idx: int | None = None
    for i, line in enumerate(lines):
        if header_re.match(line):
            start_idx = i
            break
    if start_idx is None:
        return fallback

    # Find matching closing brace (assume single-level braces).
    end_idx = len(lines)
    for i in range(start_idx + 1, len(lines)):
        stripped = lines[i].strip()
        if stripped == "}" or stripped.startswith("}"):
            end_idx = i
            break

    result: list[int | None] = []
    cursor = start_idx + 1
    for app in applications:
        target = getattr(app, "gadget_name", None)
        found: int | None = None
        for i in range(cursor, end_idx):
            stripped = lines[i].strip()
            if not stripped or stripped.startswith("#"):
                continue
            # Strip inline comment.
            code = stripped.split("#", 1)[0].strip()
            if not code:
                continue
            first = code.split()[0] if code.split() else ""
            if first == target:
                found = i + 1  # 1-based line number
                cursor = i + 1
                break
        result.append(found)
    return result


def _program_ports(
    program: "ProgramDefinition",
) -> tuple[dict[int, str], dict[int, str]]:
    """Read explicit logical-wire ports in declaration order; absence means zero."""
    from deqagram import InputPort, OutputPort
    from deq.circuit.body_validation import validate_definitions

    validate_definitions([program])
    inputs: dict[int, str] = {}
    outputs: dict[int, str] = {}
    for statement in program.body:
        if not isinstance(statement, (InputPort, OutputPort)):
            continue
        if any(decorator.name in ("START", "DELAY") for decorator in statement.decorators):
            raise ValueError("PROGRAM port declarations cannot carry timing annotations")
        direction = "INPUT" if isinstance(statement, InputPort) else "OUTPUT"
        ports = inputs if isinstance(statement, InputPort) else outputs
        if len(statement.qubit_indices) != 1:
            raise ValueError(
                f"PROGRAM {program.name!r}: each {direction} declares exactly one logical wire"
            )
        wire = statement.qubit_indices[0]
        if wire in ports:
            raise ValueError(
                f"PROGRAM {program.name!r}: duplicate {direction} wire {wire}"
            )
        ports[wire] = statement.code_name
    return inputs, outputs


def _validate_program_ports(
    program: "ProgramDefinition",
    body: Sequence[object],
    gadget_types: dict[str, pb.GadgetType],
    port_types: dict[str, int],
) -> None:
    from deqagram import (
        ConditionalCorrection,
        GadgetApplication,
        Instruction,
        VirtualCorrection,
    )

    inputs, outputs = _program_ports(program)
    for code in (*inputs.values(), *outputs.values()):
        if code not in port_types:
            raise ValueError(f"PROGRAM {program.name!r}: unknown port code {code!r}")
    live = {wire: port_types[code] for wire, code in inputs.items()}
    for statement in body:
        if isinstance(statement, Instruction) and statement.name in gadget_types:
            statement = _positional_gadget_application(
                statement, gadget_types[statement.name], program.name
            )
        if isinstance(statement, (ConditionalCorrection, VirtualCorrection)):
            if statement.wire not in live:
                raise ValueError(
                    f"PROGRAM {program.name!r}: wire {statement.wire} has no producer or INPUT declaration"
                )
        if not isinstance(statement, GadgetApplication):
            continue
        gadget = gadget_types.get(statement.gadget_name)
        if gadget is None:
            raise ValueError(
                f"PROGRAM {program.name!r}: unknown gadget {statement.gadget_name!r}"
            )
        for direction, wires, ports in (
            ("input", statement.in_indices or [], gadget.inputs),
            ("output", statement.out_indices or [], gadget.outputs),
        ):
            if len(wires) != len(ports):
                raise ValueError(
                    f"PROGRAM {program.name!r}: {statement.gadget_name} expects {len(ports)} {direction} ports, got {len(wires)}"
                )
            for wire, port in zip(wires, ports):
                if direction == "input":
                    if wire not in live:
                        raise ValueError(
                            f"PROGRAM {program.name!r}: input wire {wire} has no producer; declare INPUT for external wires"
                        )
                    if live.pop(wire) != port.ptype:
                        raise ValueError(
                            f"PROGRAM {program.name!r}: input wire {wire} has an incompatible port code"
                        )
                else:
                    if wire in live:
                        raise ValueError(
                            f"PROGRAM {program.name!r}: output wire {wire} is already produced"
                        )
                    live[wire] = port.ptype
    undeclared = live.keys() - outputs.keys()
    missing = outputs.keys() - live.keys()
    if undeclared:
        raise ValueError(
            f"PROGRAM {program.name!r}: live wires {sorted(undeclared)} need explicit OUTPUT declarations"
        )
    if missing:
        raise ValueError(
            f"PROGRAM {program.name!r}: declared OUTPUT wires {sorted(missing)} have no producer"
        )
    for wire, code in outputs.items():
        if live[wire] != port_types[code]:
            raise ValueError(
                f"PROGRAM {program.name!r}: OUTPUT wire {wire} has an incompatible port code"
            )


def _program_call_types(
    programs: dict[str, object],
    port_types: dict[str, int],
) -> dict[str, pb.GadgetType]:
    from deqagram import ProgramDefinition

    result: dict[str, pb.GadgetType] = {}
    for name, program in programs.items():
        if not isinstance(program, ProgramDefinition):
            raise TypeError(f"expected a PROGRAM definition for {name!r}")
        inputs, outputs = _program_ports(program)
        for code in (*inputs.values(), *outputs.values()):
            if code not in port_types:
                raise ValueError(f"PROGRAM {name!r}: unknown port code {code!r}")
        result[name] = pb.GadgetType(
            name=name,
            inputs=[
                pb.GadgetType.Port(ptype=port_types[code]) for code in inputs.values()
            ],
            outputs=[
                pb.GadgetType.Port(ptype=port_types[code]) for code in outputs.values()
            ],
        )
    return result


def _remap_stmt(
    stmt: object,
    wire_map: dict[int, int],
) -> object:
    """Return a copy of *stmt* with wire indices remapped."""
    from deqagram import (
        AssertStatement,
        ConditionalCorrection,
        GadgetApplication,
        Instruction,
        QubitTarget,
        RepeatBlock,
        VirtualCorrection,
    )

    if isinstance(stmt, GadgetApplication):
        return GadgetApplication(
            gadget_name=stmt.gadget_name,
            in_indices=(
                [wire_map[w] for w in stmt.in_indices]
                if stmt.in_indices
                else stmt.in_indices
            ),
            out_indices=(
                [wire_map[w] for w in stmt.out_indices]
                if stmt.out_indices
                else stmt.out_indices
            ),
            decorators=stmt.decorators,
        )
    if isinstance(stmt, VirtualCorrection):
        return VirtualCorrection(paulis=stmt.paulis, wire=wire_map[stmt.wire], decorators=stmt.decorators)
    if isinstance(stmt, ConditionalCorrection):
        return ConditionalCorrection(
            readout_offset=stmt.readout_offset,
            paulis=stmt.paulis,
            wire=wire_map[stmt.wire],
            decorators=stmt.decorators,
        )
    if isinstance(stmt, Instruction):
        new_targets = [
            (
                QubitTarget(index=wire_map[t.index])
                if isinstance(t, QubitTarget) and t.index in wire_map
                else t
            )
            for t in stmt.targets
        ]
        return Instruction(
            name=stmt.name,
            tag=stmt.tag,
            arguments=stmt.arguments,
            targets=new_targets,
            decorators=stmt.decorators,
        )
    if isinstance(stmt, RepeatBlock):
        return RepeatBlock(
            count=stmt.count,
            body=[_remap_stmt(s, wire_map) for s in stmt.body],
            decorators=stmt.decorators,
        )
    if isinstance(stmt, AssertStatement):
        return stmt
    return stmt


def _flatten_repeats(
    body: Sequence[object],
) -> list[object]:
    """Unroll all ``RepeatBlock``s in *body* (recursively)."""
    from deqagram import RepeatBlock

    result: list[object] = []
    for s in body:
        if isinstance(s, RepeatBlock):
            unrolled = _flatten_repeats(s.body)
            for _ in range(s.count):
                result.extend(unrolled)
        else:
            result.append(s)
    return result


def _positional_gadget_application(
    statement: "Instruction",
    gadget_type: pb.GadgetType,
    program_name: str,
) -> "GadgetApplication":
    from deqagram import GadgetApplication, QubitTarget

    indices = [target.index for target in statement.targets if isinstance(target, QubitTarget)]
    input_count = len(gadget_type.inputs)
    output_count = len(gadget_type.outputs)
    expected = max(input_count, output_count)
    if len(indices) != expected:
        raise ValueError(
            f"PROGRAM {program_name!r}: shortcut '{statement.name}' has "
            f"{len(indices)} qubit targets but gadget expects "
            f"{expected} (max of {input_count} inputs, {output_count} outputs)"
        )
    return GadgetApplication(
        gadget_name=statement.name,
        in_indices=indices[:input_count],
        out_indices=indices[:output_count],
        decorators=statement.decorators,
        source_line=statement.source_line,
    )


def _expand_program_calls(
    body: Sequence[object],
    program_defs: dict[str, object],
    gtype_names: set[str],
    wire_counter: list[int],
    expanding: frozenset[str] = frozenset(),
    *,
    gadget_types: dict[str, pb.GadgetType],
    port_types: dict[str, int],
    call_types: dict[str, pb.GadgetType],
    clock: Clock,
    private_gadgets: set[str] | None = None,
    metadata_defaults: dict[str, MetadataValue] | None = None,
) -> list[object]:
    """Expand sub-program references in *body*, returning a flat statement list.

    *program_defs* maps program names to their definitions.
    *gtype_names* is the set of known gadget/compose names (not expanded).
    *wire_counter* is a mutable ``[next_id]`` used to allocate fresh wire IDs.
    *expanding* tracks the call stack for cycle detection.
    *gadget_types* supplies port counts for positional calls inside sub-programs.
    *call_types* shares declared sub-program interfaces throughout the expansion.
    *clock* resolves ``START``/``DELAY`` and records each statement's timing.
    """
    from deqagram import (
        ConditionalCorrection,
        GadgetApplication,
        Instruction,
        InputPort,
        OutputPort,
        ProgramDefinition,
        RepeatBlock,
        VirtualCorrection,
    )
    from deq.circuit.body_validation import validate_metadata

    result: list[object] = []
    for stmt in body:
        inherited = metadata_defaults or {}
        own_metadata = metadata_from(getattr(stmt, "decorators", ()))
        if inherited and isinstance(stmt, (Instruction, GadgetApplication, RepeatBlock)):
            from copy import copy
            stmt = copy(stmt)
            stmt.decorators = inherited_decorators(stmt.decorators, inherited)
        timing = clock.resolve(stmt)
        called_name = (
            stmt.gadget_name if isinstance(stmt, GadgetApplication)
            else stmt.name if isinstance(stmt, Instruction) else None
        )
        if private_gadgets and called_name in private_gadgets:
            raise ValueError(
                f"@PRIVATE gadget {called_name!r} may only be called from COMPOSE definitions"
            )
        if isinstance(stmt, RepeatBlock):
            def expand_iteration() -> list[object]:
                return _expand_program_calls(
                    stmt.body, program_defs, gtype_names, wire_counter, expanding,
                    gadget_types=gadget_types, port_types=port_types,
                    call_types=call_types,
                    private_gadgets=private_gadgets, clock=clock,
                    metadata_defaults=metadata_from(stmt.decorators),
                )

            if has_timing(stmt.body):
                # START and DELAY move the shared clock, so each iteration has its own
                # times, and the schedule records them per statement object.
                for _ in range(stmt.count):
                    result.extend(expand_iteration())
            else:
                iteration = expand_iteration()
                for _ in range(stmt.count):
                    result.extend(iteration)
            if timing.declared_duration:
                raise ValueError("REPEAT has no duration; annotate its gadget calls instead")
            continue

        name: str | None = None
        caller_in: list[int] | None = None
        caller_out: list[int] | None = None
        caller_indices: list[int] | None = None
        if (
            isinstance(stmt, GadgetApplication)
            and stmt.gadget_name in program_defs
            and stmt.gadget_name not in gtype_names
        ):
            name = stmt.gadget_name
            caller_in = stmt.in_indices or []
            caller_out = stmt.out_indices or []
        elif (
            isinstance(stmt, Instruction)
            and stmt.name in program_defs
            and stmt.name not in gtype_names
        ):
            from deqagram import QubitTarget

            name = stmt.name
            caller_indices = [t.index for t in stmt.targets if isinstance(t, QubitTarget)]

        if name is None:
            from copy import copy
            stmt = copy(stmt)
            clock.schedule.statements[id(stmt)] = timing
            result.append(stmt)
            continue

        if name in expanding:
            cycle = " -> ".join([*expanding, name])
            raise ValueError(f"Recursive PROGRAM cycle detected: {cycle}")

        sub_prog = program_defs[name]
        assert isinstance(sub_prog, ProgramDefinition)
        validate_metadata(sub_prog.body, context="PROGRAM")  # pytestmut: skip[stmt.call_remove] -- nested PROGRAM calls must fail fast on invalid metadata before expansion rewrites source locations
        sub_inputs, sub_outputs = _program_ports(sub_prog)
        sub_body: list[object] = [
            item for item in sub_prog.body if not isinstance(item, (InputPort, OutputPort))
        ]
        declared_body = _flatten_repeats(sub_body)
        sub_body = _expand_program_calls(
            sub_body,
            program_defs,
            gtype_names,
            wire_counter,
            expanding | {name},
            gadget_types=gadget_types,
            port_types=port_types,
            call_types=call_types,
            private_gadgets=private_gadgets,
            metadata_defaults=inherited | metadata_from(sub_prog.decorators) | own_metadata,
            # Resolving the call checked that its declared end is within any enclosing deadline.
            clock=Clock(
                clock.schedule, timing.start,
                deadline=timing.end if timing.declared_duration else clock.deadline,
            ),
        )
        _validate_program_ports(sub_prog, declared_body, call_types, port_types)
        normalized = []
        for item in sub_body:
            application = (
                _positional_gadget_application(item, gadget_types[item.name], name)
                if isinstance(item, Instruction) and item.name in gadget_types else item
            )
            clock.schedule.statements[id(application)] = clock.schedule.statements[id(item)]
            normalized.append(application)
        sub_body = normalized
        sub_in, sub_out = list(sub_inputs), list(sub_outputs)
        if caller_indices is not None:
            if len(caller_indices) != max(len(sub_in), len(sub_out)):
                raise ValueError(
                    f"Sub-program {name!r} expects {max(len(sub_in), len(sub_out))} wire arguments, got {len(caller_indices)}"
                )
            caller_in = caller_indices[:len(sub_in)]
            caller_out = caller_indices[:len(sub_out)]
        assert caller_in is not None and caller_out is not None
        if len(caller_in) != len(sub_in):
            raise ValueError(
                f"Sub-program {name!r} expects {len(sub_in)} input wires, "
                f"got {len(caller_in)}"
            )
        if len(caller_out) != len(sub_out):
            raise ValueError(
                f"Sub-program {name!r} expects {len(sub_out)} output wires, "
                f"got {len(caller_out)}"
            )

        wire_map: dict[int, int] = {}
        for sub_w, parent_w in zip(sub_in, caller_in):
            wire_map[sub_w] = parent_w
        for sub_w, parent_w in zip(sub_out, caller_out):
            if sub_w in wire_map and wire_map[sub_w] != parent_w:
                raise ValueError(f"Sub-program {name!r}: wire {sub_w} has conflicting input and output bindings")
            wire_map[sub_w] = parent_w

        all_sub_wires: set[int] = set()
        for s in sub_body:
            if isinstance(s, GadgetApplication):
                if s.in_indices:
                    all_sub_wires.update(s.in_indices)
                if s.out_indices:
                    all_sub_wires.update(s.out_indices)
            elif isinstance(s, (VirtualCorrection, ConditionalCorrection)):
                all_sub_wires.add(s.wire)
            elif isinstance(s, Instruction):
                from deqagram import QubitTarget

                all_sub_wires.update(
                    t.index for t in s.targets if isinstance(t, QubitTarget)
                )
        for w in all_sub_wires:
            if w not in wire_map:
                wire_map[w] = wire_counter[0]
                wire_counter[0] += 1

        for s in sub_body:
            remapped = _remap_stmt(s, wire_map)
            child_timing = clock.schedule.statements[id(s)]
            if timing.declared_duration and child_timing.end > timing.end:
                raise ValueError(f"PROGRAM {name!r} exceeds its invocation duration")
            clock.schedule.statements[id(remapped)] = child_timing
            result.append(remapped)

    return result


def compile_program_for_jit(
    jit_library: jit_pb.JitLibrary,
    program_def: "ProgramDefinition",  # noqa: F821 - imported lazily by caller
    program_defs: dict[str, object] | None = None,
    codes: dict[str, "CodeDefinition"] | None = None,  # noqa: F821
) -> tuple[
    list[tuple[jit_pb.JitInstruction, "GadgetApplication"]],  # noqa: F821
    list[tuple[list[int], bool, str]],
]:
    """Compile a ``ProgramDefinition`` into a list of ``JitInstruction``s.

    Returns each emitted instruction paired with the
    :class:`GadgetApplication` it was compiled from (the shortcut
    ``Instruction`` form is normalized to ``GadgetApplication`` first),
    so callers can render a faithful header (gadget name + IN/OUT
    indices) when emitting derived artifacts.

    On success, replaces noncompiler root metadata with this PROGRAM's
    annotations, then applies explicit compiler-key overrides. The caller
    installs the returned instructions into the library.

    This entry program must be closed. Callable PROGRAMs declare their typed
    INPUT/OUTPUT interfaces explicitly; omission means zero ports.
    Wires (the
    integers in ``IN(...)`` / ``OUT(...)``) live in a single program-
    wide namespace: each integer must be produced exactly once (by
    some gadget's output port) before being consumed exactly once (by
    a later gadget's input port).

    Pauli correction pseudo-instructions (``VIRTUAL X0 wire``,
    ``VIRTUAL Z1 wire``, ``VIRTUAL Y2 wire``) toggle the constant
    column of the producer gadget's ``correction_propagation`` matrix
    without consuming the wire.

    Returns ``(instructions_with_app, assertions)`` where ``assertions``
    is a list of ``(readout_indices, expected_parity, source)`` tuples
    derived from ``ASSERT_EQ`` statements with ``rec[-k]`` targets.
    Literal bits are XORed into the expected parity. Readout indices are
    absolute over the program's flattened logical
    readout stream (``rec[-k]`` in a PROGRAM body refers to the
    ``k``-th most recent logical readout, not a physical measurement).
    """
    from deqagram import (
        AssertStatement,
        ConditionalCorrection,
        GadgetApplication,
        Instruction,
        MeasurementRecordTarget,
        QubitTarget,
        VirtualCorrection,
    )
    from deq.transpiler.compose_builder import (
        emit_conditional_correction_instruction,
    )
    from deq.circuit.body_validation import validate_metadata

    validate_metadata(program_def.body, context="PROGRAM")
    inputs, outputs = _program_ports(program_def)
    if inputs or outputs:
        raise ValueError(
            f"PROGRAM {program_def.name!r}: an entry program must have no INPUT or OUTPUT ports; "
            "call this sub-program from a closed entry program"
        )

    gtype_of_name: dict[str, int] = {
        gt.base.name: gt.base.gtype for gt in jit_library.gadget_types
    }
    private_gadgets = (
        set(jit_library.metadata["private_gadgets"])
        if "private_gadgets" in jit_library.metadata else set()
    )
    gadget_types_by_gtype: dict[int, jit_pb.JitGadgetType] = {
        gt.base.gtype: gt for gt in jit_library.gadget_types
    }
    port_types_by_ptype: dict[int, jit_pb.JitPortType] = {
        pt.base.ptype: pt for pt in jit_library.port_types
    }

    # ptype → number of logical qubits, read directly from JitPortType.k
    ptype_to_k: dict[int, int] = {pt.base.ptype: pt.k for pt in jit_library.port_types}

    instructions: list[tuple[jit_pb.JitInstruction, GadgetApplication]] = []
    program_metadata = metadata_from(program_def.decorators)
    assertions: list[tuple[list[int], bool, str]] = []
    # wire_id -> producer (gadget id, output port slot, port type, description)
    wire_producer: dict[int, _WireProducer] = {}
    next_gid = 1
    running_readouts = 0
    gid_to_index: dict[int, int] = {}
    gid_to_gadget_type: dict[int, jit_pb.JitGadgetType] = {}
    # gid -> list of (row, col) toggles for correction_propagation
    pauli_toggles: dict[int, list[tuple[int, int]]] = {}
    # absolute readout index -> (gid, local_readout_index) for resolving rec[-k]
    # in CONDITIONAL statements.
    readout_history: list[tuple[int, int]] = []
    # ptype -> synthesized identity gadget gtype (lazily created on first use)
    identity_gtype_of_ptype: dict[int, int] = {}
    next_synthetic_gtype = (
        max((gt.base.gtype for gt in jit_library.gadget_types), default=0) + 1
    )
    library_has_loss = any(
        gadget_type.base.HasField("loss_model")
        for gadget_type in jit_library.gadget_types
    )

    # Pre-expand sub-program calls and REPEAT blocks.
    body: list[object] = list(program_def.body)
    schedule = Schedule()
    if program_defs is not None or has_timing(body) or has_metadata(body):
        program_defs = program_defs or {}
        port_types = {pt.base.name: pt.base.ptype for pt in jit_library.port_types}
        gadget_types = {gt.base.name: gt.base for gt in jit_library.gadget_types}
        declared_body = _flatten_repeats(body)
        gtype_names = set(gtype_of_name) | private_gadgets
        all_wires: set[int] = set()
        for s in _flatten_repeats(body):
            if isinstance(s, GadgetApplication):
                if s.in_indices:
                    all_wires.update(s.in_indices)
                if s.out_indices:
                    all_wires.update(s.out_indices)
            elif isinstance(s, Instruction):
                all_wires.update(target.index for target in s.targets if isinstance(target, QubitTarget))
            elif isinstance(s, (VirtualCorrection, ConditionalCorrection)):
                all_wires.add(s.wire)
        wire_counter = [max(all_wires, default=-1) + 1]
        call_types = _program_call_types(program_defs, port_types) | gadget_types
        body = _expand_program_calls(
            body, program_defs, gtype_names, wire_counter,
            gadget_types=gadget_types,
            port_types=port_types,
            call_types=call_types,
            private_gadgets=private_gadgets,
            clock=Clock(schedule),
        )
        _validate_program_ports(
            program_def, declared_body, call_types, port_types,
        )
    body = _flatten_repeats(body)

    for stmt in body:
        called_name = (
            stmt.gadget_name if isinstance(stmt, GadgetApplication)
            else stmt.name if isinstance(stmt, Instruction) else None
        )
        if called_name in private_gadgets:
            raise ValueError(
                f"PROGRAM {program_def.name!r}: @PRIVATE gadget {called_name!r} "
                "may only be called from COMPOSE definitions"
            )
        # ASSERT_EQ resolves against the running logical readout stream.
        if isinstance(stmt, AssertStatement):
            if not stmt.targets:
                raise ValueError(
                    f"PROGRAM {program_def.name!r}: ASSERT_EQ requires at least one value"
                )
            readout_indices: list[int] = []
            expected_parity = False
            for target in stmt.targets:
                if isinstance(target, MeasurementRecordTarget):
                    if target.offset <= 0 or target.offset > running_readouts:
                        raise ValueError(
                            f"PROGRAM {program_def.name!r}: ASSERT_EQ rec[-{target.offset}] "
                            f"out of range (only {running_readouts} readouts so far)"
                        )
                    readout_indices.append(running_readouts - target.offset)
                elif (
                    isinstance(target, QubitTarget)
                    and not target.inverted
                    and target.index in (0, 1)
                ):
                    expected_parity ^= bool(target.index)
                else:
                    raise ValueError(
                        f"PROGRAM {program_def.name!r}: ASSERT_EQ only supports "
                        f"rec[-k] targets and literal bits 0 or 1; got {target}"
                    )
            source = "ASSERT_EQ " + " ".join(str(target) for target in stmt.targets)
            assertions.append((readout_indices, expected_parity, source))
            continue

        # Shortcut form: ``GadgetName q1 q2 ...`` is parsed as ``Instruction``;
        # promote to a GadgetApplication. The qubit list is fed (as a prefix)
        # to both the gadget's input and output ports — gadgets with no
        # inputs (like ``PrepareZ``) get an empty in_indices, gadgets with
        # no outputs (like ``MeasureZ``) get an empty out_indices.
        if isinstance(stmt, Instruction) and stmt.name in gtype_of_name:
            application = _positional_gadget_application(
                stmt, gadget_types_by_gtype[gtype_of_name[stmt.name]].base, program_def.name,
            )
            if id(stmt) in schedule.statements:
                schedule.statements[id(application)] = schedule.statements[id(stmt)]
            stmt = application

        # VIRTUAL Pauli correction pseudo-instructions: ``VIRTUAL X0*Y1 wire``.
        if isinstance(stmt, VirtualCorrection):
            wire = stmt.wire
            if wire not in wire_producer:
                raise ValueError(
                    f"PROGRAM {program_def.name!r}: {stmt} references "
                    f"wire {wire} which has no producer"
                )
            producer = wire_producer[wire]
            gadget_type = gid_to_gadget_type[producer.gid]

            port_ptype = gadget_type.base.outputs[producer.port].ptype
            if port_ptype in ptype_to_k:
                k = ptype_to_k[port_ptype]
            else:
                raise ValueError(
                    f"PROGRAM {program_def.name!r}: VIRTUAL requires code "
                    f"definitions (pass codes= to compile_program_for_jit)"
                )

            row_offset = sum(
                len(
                    port_types_by_ptype[
                        gadget_type.base.outputs[p].ptype
                    ].base.observables
                )
                for p in range(producer.port)
            )
            const_col = gadget_type.base.correction_propagation.cols - 1

            if producer.gid not in pauli_toggles:
                pauli_toggles[producer.gid] = []
            for pauli_type, qubit_index in stmt.paulis:
                if qubit_index >= k:
                    raise ValueError(
                        f"PROGRAM {program_def.name!r}: {stmt} qubit index "
                        f"{qubit_index} out of range "
                        f"(port on wire {wire} has {k} logical qubits)"
                    )
                if pauli_type in ("X", "Y"):
                    pauli_toggles[producer.gid].append(
                        (row_offset + 2 * qubit_index + 1, const_col)
                    )
                if pauli_type in ("Z", "Y"):
                    pauli_toggles[producer.gid].append(
                        (row_offset + 2 * qubit_index, const_col)
                    )
            continue

        # CONDITIONAL pseudo-instruction: ``CONDITIONAL rec[-k] X0*Y1 wire``.
        # Emits a synthesized "identity" gadget that consumes the wire from
        # its current producer and re-outputs it, carrying a
        # ``remote_conditional_correction`` modifier conditioned on the
        # k-th most recent logical readout.
        if isinstance(stmt, ConditionalCorrection):
            wire = stmt.wire
            if wire not in wire_producer:
                raise ValueError(
                    f"PROGRAM {program_def.name!r}: {stmt} references "
                    f"wire {wire} which has no producer"
                )
            producer = wire_producer[wire]
            if producer.ptype not in port_types_by_ptype:
                raise ValueError(
                    f"PROGRAM {program_def.name!r}: {stmt} references wire "
                    f"{wire} whose port type {producer.ptype} is not in the "
                    f"JIT library"
                )

            gid = next_gid
            next_gid += 1
            instruction, new_identity_gt, next_synthetic_gtype = (
                emit_conditional_correction_instruction(
                    conditional=stmt,
                    error_context=f"PROGRAM {program_def.name!r}",
                    wire_ptype=producer.ptype,
                    wire_source=(producer.gid, producer.port),
                    readout_history=readout_history,
                    port_types_by_ptype=port_types_by_ptype,
                    identity_gtype_of_ptype=identity_gtype_of_ptype,
                    next_synthetic_gtype=next_synthetic_gtype,
                    gid=gid,
                    include_loss_model=library_has_loss,
                )
            )
            if new_identity_gt is not None:
                jit_library.gadget_types.append(new_identity_gt)
                gadget_types_by_gtype[new_identity_gt.base.gtype] = new_identity_gt

            identity_jit_gt = gadget_types_by_gtype[
                identity_gtype_of_ptype[producer.ptype]
            ]

            # Synthesize a GadgetApplication for the returned tuple (used by
            # downstream rendering/logging). It re-uses ``wire`` as the
            # single in/out binding.
            synthetic_app = GadgetApplication(
                gadget_name=identity_jit_gt.base.name,
                in_indices=[wire],
                out_indices=[wire],
            )
            if id(stmt) in schedule.statements:
                schedule.statements[id(synthetic_app)] = schedule.statements[id(stmt)]
            instructions.append((instruction, synthetic_app))
            gid_to_index[gid] = len(instructions) - 1
            gid_to_gadget_type[gid] = identity_jit_gt

            # Identity gadget has no readouts; do not update readout_history.

            # The identity gadget becomes the new producer of the wire.
            wire_producer[wire] = _WireProducer(
                gid=gid,
                port=0,
                ptype=producer.ptype,
                desc=f"step {gid} (CONDITIONAL {stmt!s}, identity gadget output port 0)",
            )
            continue

        if not isinstance(stmt, GadgetApplication):
            if isinstance(stmt, Instruction):
                raise ValueError(
                    f"PROGRAM {program_def.name!r}: unknown gadget "
                    f"{stmt.name!r}; available: {sorted(gtype_of_name)}"
                )
            raise ValueError(
                f"PROGRAM {program_def.name!r}: unsupported statement "
                f"{type(stmt).__name__}; only gadget applications are supported"
            )
        if stmt.gadget_name not in gtype_of_name:
            raise ValueError(
                f"PROGRAM {program_def.name!r}: unknown gadget "
                f"{stmt.gadget_name!r}; available: {sorted(gtype_of_name)}"
            )

        gtype = gtype_of_name[stmt.gadget_name]
        gadget_type = gadget_types_by_gtype[gtype]
        in_indices = stmt.in_indices or []
        out_indices = stmt.out_indices or []

        expected_in = len(gadget_type.base.inputs)
        if len(in_indices) != expected_in:
            raise ValueError(
                f"PROGRAM {program_def.name!r}: gadget {stmt.gadget_name!r} "
                f"expects {expected_in} input ports, got {len(in_indices)}"
            )
        expected_out = len(gadget_type.base.outputs)
        if len(out_indices) != expected_out:
            raise ValueError(
                f"PROGRAM {program_def.name!r}: gadget {stmt.gadget_name!r} "
                f"expects {expected_out} output ports, got {len(out_indices)}"
            )

        connectors: list[pb.Gadget.Connector] = []
        for slot, wire in enumerate(in_indices):
            if wire not in wire_producer:
                raise ValueError(
                    f"PROGRAM {program_def.name!r}: input wire {wire} of "
                    f"{stmt.gadget_name!r} has no producer"
                )
            producer = wire_producer.pop(wire)
            expected_ptype = gadget_type.base.inputs[slot].ptype
            if producer.ptype != expected_ptype:
                raise ValueError(
                    f"PROGRAM {program_def.name!r}: input wire {wire} of "
                    f"{stmt.gadget_name!r} (slot {slot}) has port type "
                    f"{producer.ptype}, expected {expected_ptype}"
                )
            connectors.append(pb.Gadget.Connector(gid=producer.gid, port=producer.port))

        gadget_metadata = metadata_from(stmt.decorators)
        if TIMING_METADATA_KEY in gadget_metadata:
            raise ValueError(
                f"PROGRAM {program_def.name!r}: gadget metadata key "
                f"{TIMING_METADATA_KEY!r} is reserved for START and DELAY"
            )
        gid = next_gid
        next_gid += 1
        instructions.append(
            (
                jit_pb.JitInstruction(
                    gadget=pb.Gadget(
                        gtype=gtype, gid=gid, connectors=connectors,
                        metadata=gadget_metadata or None,
                    )
                ),
                stmt,
            )
        )
        gid_to_index[gid] = len(instructions) - 1
        gid_to_gadget_type[gid] = gadget_type
        running_readouts += len(gadget_type.base.readouts)
        for local_r in range(len(gadget_type.base.readouts)):
            readout_history.append((gid, local_r))

        for slot, wire in enumerate(out_indices):
            if wire in wire_producer:
                raise ValueError(
                    f"PROGRAM {program_def.name!r}: output wire {wire} of "
                    f"{stmt.gadget_name!r} (slot {slot}) is already produced "
                    "by an earlier gadget"
                )
            line_suffix = (
                f" at line {stmt.source_line}" if stmt.source_line is not None else ""
            )
            wire_producer[wire] = _WireProducer(
                gid=gid,
                port=slot,
                ptype=gadget_type.base.outputs[slot].ptype,
                desc=(
                    f"step {gid} ({stmt.gadget_name}{line_suffix}, "
                    f"output port {slot})"
                ),
            )

    if wire_producer:
        loc = (
            f" ({program_def.source_file})"
            if program_def.source_file is not None
            else ""
        )
        msg_lines = [
            f"PROGRAM {program_def.name!r}{loc}: dangling output wires "
            "(produced but never consumed). Every output wire of every "
            "gadget application in a PROGRAM must be consumed by a later "
            "gadget application in a closed entry program. "
            "Fix by adding a consumer (e.g. a "
            "measurement gadget) for each wire below:",
        ]
        for wire in sorted(wire_producer):
            msg_lines.append(f"    wire {wire}: produced by {wire_producer[wire].desc}")
        raise ValueError("\n".join(msg_lines))

    for toggle_gid, toggles in pauli_toggles.items():
        idx = gid_to_index[toggle_gid]
        instr = instructions[idx][0]
        toggle_gadget_type = gid_to_gadget_type[toggle_gid]

        n_out = toggle_gadget_type.base.correction_propagation.rows
        n_in = toggle_gadget_type.base.correction_propagation.cols - 1

        toggle_set: set[tuple[int, int]] = set()
        for pos in toggles:
            toggle_set ^= {pos}

        if toggle_set:
            toggle_matrix = bitmatrix_from_sparse(toggle_set, rows=n_out, cols=n_in + 1)
            instr.gadget.modifier.correction_propagation_mod.toggle.CopyFrom(
                toggle_matrix
            )

    consumers: dict[int, int] = {}
    for instruction, _ in instructions:
        references = instruction.gadget.modifier.remote_conditional_correction.remote_readouts
        for source_gid in {reference.gid for reference in references}:
            consumers[source_gid] = consumers.get(source_gid, 0) + 1
    for instruction, _ in instructions:
        instruction.gadget.expected_remote_references = consumers.get(instruction.gadget.gid, 0)
    if schedule.used:
        instructions, assertions = order_program(
            [(instruction, application, len(gid_to_gadget_type[instruction.gadget.gid].base.readouts))
             for instruction, application in instructions],
            assertions, schedule,
        )
    attach_assertion_metadata(
        [instruction for instruction, _ in instructions],
        assertions,
        {gadget_type.base.gtype: len(gadget_type.base.readouts) for gadget_type in jit_library.gadget_types},
    )
    for key in list(jit_library.metadata):
        if key not in COMPILER_METADATA_KEYS:
            del jit_library.metadata[key]
    jit_library.metadata.update(program_metadata)
    return instructions, assertions


ASSERTIONS_METADATA_KEY = "assertions"


def attach_assertion_metadata(
    instructions: list[jit_pb.JitInstruction],
    assertions: list[tuple[list[int], bool, str]],
    readout_counts: dict[int, int],
) -> None:
    """Record ``ASSERT_EQ`` parities on the gadgets that complete them.

    The assertions are reduced by GF(2) elimination so that every row has a
    distinct *pivot*: its largest program-wide logical readout index. A row
    ``{"readouts": [i, ..., pivot], "value": v}`` is stored in
    ``metadata["assertions"]`` of the instruction producing ``pivot``; the
    reduced rows are equivalent to the original assertions. A streaming
    sampler can therefore fix each pivot readout when it reaches that gadget,
    after every other readout in the row is known. Consistent redundant
    assertions are dropped; a contradiction is stored on the last instruction
    as a row with no readouts and value ``true``, which samplers reject.
    """
    owners: list[int] = []
    for position, instruction in enumerate(instructions):
        if ASSERTIONS_METADATA_KEY in instruction.gadget.metadata:
            raise ValueError(
                f"gadget metadata key {ASSERTIONS_METADATA_KEY!r} is reserved for ASSERT_EQ"
            )
        owners.extend([position] * readout_counts[instruction.gadget.gtype])
    rows: dict[int, tuple[frozenset[int], bool]] = {}
    contradictory = False
    for readout_indices, expected, _source in assertions:
        row: frozenset[int] = frozenset()
        for index in readout_indices:
            row ^= {index}
        value = bool(expected)
        while row:
            pivot = max(row)
            if pivot not in rows:
                rows[pivot] = (row, value)
                break
            other_row, other_value = rows[pivot]
            row, value = row ^ other_row, value ^ other_value
        else:
            contradictory |= value
    by_owner: dict[int, list[dict[str, object]]] = {}
    for pivot, (row, value) in sorted(rows.items()):
        by_owner.setdefault(owners[pivot], []).append(
            {"readouts": sorted(row), "value": value}
        )
    if contradictory and instructions:
        by_owner.setdefault(len(instructions) - 1, []).append({"readouts": [], "value": True})
    for position, entries in by_owner.items():
        instructions[position].gadget.metadata[ASSERTIONS_METADATA_KEY] = entries


def export_program_stim(
    jit_library: jit_pb.JitLibrary,
    gadgets_by_name: dict[str, "GadgetDefinition"],  # noqa: F821
    gtype_to_name: dict[int, str],
    flatten_body: object,
    program_def: "ProgramDefinition",  # noqa: F821
    program_applications: list["GadgetApplication"],  # noqa: F821
    assertions: list[tuple[list[int], bool, str]] | None = None,
    *,
    include_passthrough_noise: bool = True,
) -> str:
    """Return program Stim text; use :func:`iter_program_stim` to stream it."""
    return "".join(
        iter_program_stim(
            jit_library,
            gadgets_by_name,
            gtype_to_name,
            flatten_body,
            program_def,
            program_applications,
            assertions,
            include_passthrough_noise=include_passthrough_noise,
        )
    )


def iter_program_stim(
    jit_library: jit_pb.JitLibrary,
    gadgets_by_name: dict[str, "GadgetDefinition"],  # noqa: F821
    gtype_to_name: dict[int, str],
    flatten_body: object,
    program_def: "ProgramDefinition",  # noqa: F821
    program_applications: list["GadgetApplication"],  # noqa: F821
    assertions: list[tuple[list[int], bool, str]] | None = None,
    *,
    include_passthrough_noise: bool = True,
) -> Iterator[str]:
    """Yield gadget bodies (in program invocation order) as Stim text chunks.

    Each gadget body lives in its own local qubit namespace anchored on
    its ``INPUT`` / ``OUTPUT`` port ``qubit_indices``. To produce a
    single self-consistent stim circuit we:

    * Track per-wire physical qubit ids in a single program-wide
      namespace. The first time a wire is produced (an ``OUTPUT``
      port), physical ids are allocated for it.
    * On each gadget invocation, build a ``local → physical`` map by
      pairing each ``INPUT`` port's ``qubit_indices`` with its incoming
      wire's physical ids. If the same gadget-local qubit also appears
      in an ``OUTPUT`` port (passthrough), the physical id is reused;
      otherwise a reset, retired physical id is reused, or a fresh id is allocated.
    * Ancilla qubits — those referenced by body instructions but not
      bound to any port — use the same allocator.
    * Body ``Instruction``s are emitted with qubit targets remapped
      from local to physical ids. ``REPEAT`` blocks are unrolled by
      ``flatten_body``. Non-``Instruction`` body items (ports,
      READOUT/CHECK/ERROR/ASSERT) are skipped.
    * Any physical id used by the gadget that is *not* exported via
      an ``OUTPUT`` port is reset with a trailing ``R`` instruction
      and released for reuse by later gadgets. Live output qubits are not released.

    A header comment per invocation prints the local→physical map.
    """
    from deqagram import (
        Instruction,
        LossTarget,
        PauliTarget,
        PhysicalMeasurementTarget,
        PreselectStatement,
        QubitTarget,
        Target,
    )
    from deqagram import MeasurementRecordTarget
    from deq.transpiler.circuits.metadata import (
        PASSTHROUGH_NOISE_INSTRUCTIONS,
        instruction_num_measurements,
    )

    if assertions:
        yield _render_rhai_assertion_block(assertions, program_def) + "\n"
    separator = ""
    delivered_ns = 0
    next_physical = 0
    free_physicals: list[int] = []

    def allocate_physical() -> int:
        nonlocal next_physical
        if free_physicals:
            return free_physicals.pop()
        physical = next_physical
        next_physical += 1
        return physical

    next_meas_idx = 0
    # Sample loss only when the compiled library carries the metadata a decoder
    # needs to explain it; the ``none`` loss model leaves every gadget without it.
    library_models_loss = any(
        gadget_type.base.HasField("loss_model")
        for gadget_type in jit_library.gadget_types
    )
    # (gid, port_index) -> list of physical qubit ids for that output port
    output_physicals: dict[tuple[int, int], list[int]] = {}

    source_lines = _program_source_lines(program_def, program_applications)

    for jit_instr, application, source_line in zip(
        jit_library.program, program_applications, source_lines
    ):
        timing = gadget_timing(jit_instr.gadget)
        if timing is not None:
            end_ns = timing.end
            if end_ns < delivered_ns:
                raise ValueError("timed program is not ordered by completion time")
            if end_ns > delivered_ns:
                delta = end_ns - delivered_ns
                yield separator + f"#!delay {delta // 1_000_000_000}.{delta % 1_000_000_000:09d}"
                separator = "\n\n"
                delivered_ns = end_ns
        gid = jit_instr.gadget.gid
        gtype = jit_instr.gadget.gtype
        name = gtype_to_name.get(gtype, f"<gtype={gtype}>")

        # Synthesised identity gadgets host the
        # ``remote_conditional_correction`` modifier emitted from a
        # PROGRAM-level or COMPOSE-level ``CONDITIONAL`` statement
        # (see :func:`emit_conditional_correction_instruction`).
        # They are purely propagation nodes — no measurements, no
        # circuit instructions — and pass each input wire's physical
        # qubits straight through to the matching output port.  The
        # conditional Pauli the modifier applies is a *frame*
        # correction that lives in the JIT propagation matrices, not
        # in the stim circuit, so the exported stim circuit need only
        # forward the physicals.
        if name not in gadgets_by_name and _is_synthesised_identity_gadget(name):
            if len(jit_instr.gadget.connectors) != 1:
                raise ValueError(
                    f"G{gid}/{name}: synthesised identity gadget must "
                    f"have exactly 1 connector, got "
                    f"{len(jit_instr.gadget.connectors)}"
                )
            conn = jit_instr.gadget.connectors[0]
            key = (conn.gid, conn.port)
            if key not in output_physicals:
                raise ValueError(
                    f"G{gid}/{name}: input port references "
                    f"(gid={conn.gid}, port={conn.port}) which has no "
                    "registered output physicals"
                )
            producer_phys = list(output_physicals[key])
            output_physicals[(gid, 0)] = producer_phys
            yield (
                separator + f"# G{gid}: {name} "
                f"(synthesised identity: CONDITIONAL passthrough)"
                f"{_format_source_line(source_line, program_def)}"
            )
            separator = "\n\n"
            continue

        if name not in gadgets_by_name:
            raise ValueError(
                f"cannot export stim: gadget {name!r} (gtype={gtype}) "
                "has no source GadgetDefinition"
            )
        body = list(gadgets_by_name[name].body)
        flattened = list(flatten_body(body, for_simulate=True))  # type: ignore[operator]

        input_ports = gadgets_by_name[name].input_ports
        output_ports = gadgets_by_name[name].output_ports

        connectors = list(jit_instr.gadget.connectors)
        if len(connectors) != len(input_ports):
            raise ValueError(
                f"G{gid}/{name}: {len(connectors)} connectors but "
                f"{len(input_ports)} INPUT ports"
            )

        local_to_physical: dict[int, int] = {}

        # Bind input ports.
        for port, conn in zip(input_ports, connectors):
            key = (conn.gid, conn.port)
            if key not in output_physicals:
                raise ValueError(
                    f"G{gid}/{name}: input port references "
                    f"(gid={conn.gid}, port={conn.port}) which has no "
                    "registered output physicals"
                )
            producer_phys = output_physicals[key]
            if len(producer_phys) != len(port.qubit_indices):
                raise ValueError(
                    f"G{gid}/{name}: INPUT port has {len(port.qubit_indices)} "
                    f"qubits but producer wire has {len(producer_phys)}"
                )
            for local_q, phys_q in zip(port.qubit_indices, producer_phys):
                local_to_physical.setdefault(local_q, phys_q)

        # Bind output ports without releasing any of this gadget's inputs yet.
        for port_index, port in enumerate(output_ports):
            phys_for_port: list[int] = []
            for local_q in port.qubit_indices:
                if local_q not in local_to_physical:
                    local_to_physical[local_q] = allocate_physical()
                phys_for_port.append(local_to_physical[local_q])
            output_physicals[(gid, port_index)] = phys_for_port

        # Bind ancilla qubits (used in body but not in any port).
        body_qubits: set[int] = set()
        for stmt in flattened:
            if isinstance(stmt, Instruction):
                for t in stmt.targets:
                    if isinstance(t, (QubitTarget, PauliTarget, LossTarget)):
                        body_qubits.add(t.index)
        for local_q in sorted(body_qubits):
            if local_q not in local_to_physical:
                local_to_physical[local_q] = allocate_physical()

        # Compute physicals to reset: every physical touched by this
        # gadget that is not exported via an output port.
        exported = {
            phys
            for port_index in range(len(output_ports))
            for phys in output_physicals[(gid, port_index)]
        }
        used_physicals = set(local_to_physical.values())
        dying = sorted(used_physicals - exported)

        header_lines = [
            f"# G{gid}: {_format_application(application)}{_format_source_line(source_line, program_def)}"
        ]
        if local_to_physical:
            mapping_str = ", ".join(
                f"{local}->{phys}" for local, phys in sorted(local_to_physical.items())
            )
            header_lines.append(f"# qubit map (local->physical): {mapping_str}")

        body_lines: list[str] = []
        preselect_indices = [
            i for i, s in enumerate(flattened) if isinstance(s, PreselectStatement)
        ]
        has_preselect = bool(preselect_indices)
        last_preselect_index = preselect_indices[-1] if has_preselect else -1
        if has_preselect:
            body_lines.append("SELECT {")
        gadget_start_meas = next_meas_idx
        for stmt_index, stmt in enumerate(flattened):
            if isinstance(stmt, PreselectStatement):
                rec_offsets: list[int] = []
                for condition in stmt.conditions:
                    if isinstance(condition, MeasurementRecordTarget):
                        abs_idx = next_meas_idx - condition.offset
                    elif isinstance(condition, PhysicalMeasurementTarget):
                        abs_idx = gadget_start_meas + condition.index
                    else:
                        raise ValueError(
                            f"G{gid}/{name}: PRESELECT condition has unsupported "
                            f"target type {type(condition).__name__}"
                        )
                    rec_offset = next_meas_idx - abs_idx
                    if rec_offset < 1:
                        raise ValueError(
                            f"G{gid}/{name}: PRESELECT target resolves to "
                            f"rec[-{rec_offset}] — the target measurement must "
                            f"have already been produced inside the enclosing "
                            f"SELECT block"
                        )
                    rec_offsets.append(rec_offset)
                # QDK REQUIRE succeeds when the XOR of its (possibly negated)
                # targets equals 0.  Deq PRESELECT succeeds when the XOR of
                # its targets equals ``expected_value``.  When
                # ``expected_value == 1``, negating a single target flips the
                # overall parity and yields the desired condition.
                require_terms = [f"rec[-{off}]" for off in rec_offsets]
                if stmt.expected_value == 1:
                    require_terms[0] = f"!{require_terms[0]}"
                body_lines.append(f"    REQUIRE {' '.join(require_terms)}")
                if stmt_index == last_preselect_index:
                    body_lines.append("}")
                continue
            if not isinstance(stmt, Instruction):
                continue
            if stmt.name.upper() in PASSTHROUGH_NOISE_INSTRUCTIONS and (
                not library_models_loss or not include_passthrough_noise
            ):
                continue
            new_targets: list[Target] = []
            for t in stmt.targets:
                if isinstance(t, QubitTarget):
                    new_targets.append(
                        QubitTarget(
                            index=local_to_physical[t.index],
                            inverted=t.inverted,
                        )
                    )
                elif isinstance(t, PauliTarget):
                    new_targets.append(
                        PauliTarget(
                            pauli=t.pauli,
                            index=local_to_physical[t.index],
                            inverted=t.inverted,
                        )
                    )
                elif isinstance(t, LossTarget):
                    # Drop only the loss target, so Pauli targets and the
                    # correlated-error chain's probabilities are preserved.
                    if library_models_loss and include_passthrough_noise:
                        new_targets.append(
                            LossTarget(index=local_to_physical[t.index])
                        )
                else:
                    new_targets.append(t)
            remapped = Instruction(
                name=stmt.name,
                tag=stmt.tag,
                arguments=list(stmt.arguments),
                targets=new_targets,
            )
            body_lines.append(str(remapped))
            next_meas_idx += instruction_num_measurements(str(stmt))

        if dying:
            body_lines.append("R " + " ".join(str(p) for p in dying))
            free_physicals.extend(dying)

        yield separator + "\n".join(header_lines + body_lines)
        separator = "\n\n"

    if separator:
        yield "\n"


def _program_assert_source_lines(
    program_def: object,
    count: int,
) -> list[int | None]:
    """Return source line numbers (1-based) for the first ``count``
    ``ASSERT_EQ`` statements inside ``program_def``'s PROGRAM block.

    Re-reads ``program_def.source_file`` and walks the body of
    ``PROGRAM <name> { ... }``. Returns ``[None] * count`` if the file
    is missing or the block can't be located.
    """
    fallback: list[int | None] = [None] * count

    name = getattr(program_def, "name", None)
    source = getattr(program_def, "source_file", None)
    if not source or not name:
        return fallback
    try:
        text = open(source, encoding="utf-8").read()
    except OSError:
        return fallback

    lines = text.splitlines()
    header_re = re.compile(rf"^\s*PROGRAM\s+{re.escape(name)}\b")
    start_idx: int | None = None
    for i, line in enumerate(lines):
        if header_re.match(line):
            start_idx = i
            break
    if start_idx is None:
        return fallback

    end_idx = len(lines)
    for i in range(start_idx + 1, len(lines)):
        stripped = lines[i].strip()
        if stripped == "}" or stripped.startswith("}"):
            end_idx = i
            break

    found: list[int | None] = []
    for i in range(start_idx + 1, end_idx):
        stripped = lines[i].strip()
        if not stripped or stripped.startswith("#"):
            continue
        code = stripped.split("#", 1)[0].strip()
        if code.split()[:1] == ["ASSERT_EQ"]:
            found.append(i + 1)
            if len(found) == count:
                break
    while len(found) < count:
        found.append(None)
    return found


def _render_rhai_assertion_block(
    assertions: list[tuple[list[int], bool, str]],
    program_def: object,
    *,
    include_measurements: bool = True,
) -> str:
    """Render ``ASSERT_EQ`` statements as an embedded ``#!rhai`` block.

    Each assertion contributes one check inside the generated
    ``is_logical_error`` function: the XOR of the named readout bits must
    equal the expected parity, otherwise the shot is flagged as a logical error.
    Each check is annotated with the source file and line number of the
    originating ``ASSERT_EQ`` statement to aid debugging. The function
    returns ``true`` on the first failed check. With
    ``include_measurements=False`` it takes only ``(shot, readouts)``, so the
    simulator skips converting each shot's physical measurements.
    """
    src_lines = _program_assert_source_lines(program_def, len(assertions))
    source_file = getattr(program_def, "source_file", None)
    file_label = os.path.basename(source_file) if source_file else None

    arguments = "shot, readouts, measurements" if include_measurements else "shot, readouts"
    lines = [
        "#!rhai",
        "# // Auto-generated from PROGRAM assertion statements.",
        f"# fn is_logical_error({arguments}) {{",
    ]
    for (readout_indices, expected, source), line_no in zip(assertions, src_lines):
        expected_str = "true" if expected else "false"
        parity = " ^ ".join(f"readouts[{index}]" for index in readout_indices) or "false"
        if line_no is not None and file_label:
            location = f"  ({file_label}:{line_no})"
        elif line_no is not None:
            location = f"  (line {line_no})"
        else:
            location = ""
        lines.append(f"#     // {source}{location}")
        lines.append(
            f"#     if ({parity}) != {expected_str} {{ return true; }}"
        )
    lines.append("#     false")
    lines.append("# }")
    return "\n".join(lines) + "\n"


@arguably.command
def compile_(
    jit_file: str,
    *,
    out: str | None = None,
) -> None:
    """
    Compile a .deq.jit file into a static .deq.bin file.

    Uses the program already embedded in the .deq.jit file (produced by
    transpile with --program).
    """
    # Load the JIT library
    with open(jit_file, "rb") as f:
        jit_library = jit_pb.JitLibrary.FromString(f.read())

    if not jit_library.program:
        raise ValueError(
            f"No program found in {jit_file}. "
            f"Use transpile with --program to embed one."
        )

    # Compile to deq.bin
    deq_bin = static_jit_compiler(jit_library)

    # Determine output path
    if out is None:
        base = os.path.splitext(jit_file)[0]
        if base.endswith(".deq"):
            base = base[:-4]
        out = f"{base}.deq.bin"

    # Write binary output
    with open(out, "wb") as f:
        f.write(deq_bin.SerializeToString())

    # Also write text representation
    with open(f"{out}.txt", "w", encoding="utf-8") as f:
        f.write(str(deq_bin))

    print(f"Compiled JIT program to: {out}")
    print(
        f"  Instructions: {len(deq_bin.program)} (including gadgets, check models and error models)"
    )


def parse_jit_program(
    jit_library: jit_pb.JitLibrary,
    program: str,
    program_defs: dict[str, object] | None = None,
    codes: dict[str, "CodeDefinition"] | None = None,  # noqa: F821
) -> list[jit_pb.JitInstruction]:
    """Parse a ``.deq`` PROGRAM body string and return JIT instructions.

    *program* should contain the **body** of a ``PROGRAM`` block in
    ``.deq`` syntax (one statement per line), e.g.::

        PrepareZ OUT(0)
        Idle IN(0) OUT(0)
        MeasureZ IN(0)

    *program_defs* is an optional mapping of sub-program names to their
    ``ProgramDefinition`` objects.  When a gadget application in the
    program body references a name found in *program_defs* (rather than
    in *jit_library*), the sub-program is inlined with wire indices
    remapped.

    Pauli corrections use the ``VIRTUAL`` keyword, e.g.
    ``VIRTUAL X0 0`` applies an X correction on logical qubit 0
    of the gadget that produced wire 0. Multi-Pauli products
    are supported: ``VIRTUAL X0*Z1 0``.

    This is a public API for programmatic use.
    """
    from deqagram import ProgramDefinition
    from deq.circuit.parser import parse

    wrapped = f"PROGRAM InlineProgram {{\n{program}\n}}"
    deq_file = parse(wrapped)
    all_program_defs = [
        d for d in deq_file.definitions if isinstance(d, ProgramDefinition)
    ]
    if not all_program_defs:
        raise ValueError("Failed to parse program body as .deq PROGRAM block")
    # Merge any additional program definitions from the parsed text
    # (excluding the inline program itself).
    merged_defs: dict[str, object] = dict(program_defs) if program_defs else {}
    for d in all_program_defs[1:]:
        merged_defs.setdefault(d.name, d)
    compiled, _assertions = compile_program_for_jit(
        jit_library, all_program_defs[0], merged_defs or None, codes=codes
    )
    return [instr for instr, _app in compiled]
