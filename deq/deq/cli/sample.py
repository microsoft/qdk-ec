# pylint: disable=no-member,import-outside-toplevel,too-many-return-statements
#   no-member: protobuf generated classes do not have members detected by pylint
#   import-outside-toplevel: optional backends and compilation paths are loaded lazily
"""Unified sampling command.

Samples measurement outcomes from ``.stim`` circuits or ``.deq`` source
files.  When given ``.deq`` input, the file is first compiled through
the JIT transpiler and static compiler to produce a ``.stim`` circuit.

Examples::

    # Sample directly with the portable QDK backend (default)
    deq sample circuit.stim --shots 10

    # Use Stim's faster native sampler when available
    deq sample circuit.stim --simulator stim --shots 10

    # Compile .deq, strip noise, sample, and interpret syndromes
    deq sample circuit.deq --program MyProg --noiseless --interpret --shots 5

    # Fast recompilation with a pre-compiled JIT library
    deq sample circuit.deq --program MyProg --jit lib.deq.jit --noiseless --interpret

    # Sample from a .stim file and interpret against a .deq.bin
    deq sample circuit.stim --interpret --bin circuit.deq.bin --shots 5
"""

import io
import os
import re
import sys
import tempfile
from contextlib import redirect_stdout

import arguably

import deq.proto.deq_bin_pb2 as pb
import deq.proto.deq_jit_pb2 as jit_pb
from deq.noise import strip_noise as _strip_noise_text
from deq.cli.interpret import interpret_measurements
from deq.cli.jit import transpile, compile_, jit_compile_program_to_file
from deq.sampler import ShotSample, Simulator, compile_sampler
from deq.cli.util import load_deq_files
from deq.circuit.body_validation import is_private
from deqagram import GadgetDefinition
from deq.defaults import DEFAULT_MAX_PRESELECT_ATTEMPTS
from deq.transpiler.circuits.metadata import (
    instruction_num_measurements,
    repeat_block_count,
    split_stim_instruction,
)

_require_target_pattern = re.compile(r"(!?)rec\[-(\d+)\]")
_selection_pattern = re.compile(r"(?:SELECT|PREPARE)\s*\{", re.IGNORECASE)


def _expand_repeat_blocks(stim_text: str) -> str:
    lines = stim_text.splitlines()

    def expand_block_recursive(
        line_index: int, enclosing_block_header: str | None
    ) -> tuple[list[str], int, str | None]:
        expanded: list[str] = []
        while line_index < len(lines):
            raw_line = lines[line_index]
            line = raw_line.partition("#")[0].strip()
            line_index += 1

            if line == "}":
                if enclosing_block_header is None:
                    raise ValueError("unexpected closing brace")
                return expanded, line_index, raw_line

            repeat_count = repeat_block_count(split_stim_instruction(raw_line))
            if repeat_count is not None:
                body, line_index, _ = expand_block_recursive(line_index, line)
                expanded.extend(body * repeat_count)
                continue
            if line.upper().startswith("REPEAT"):
                raise ValueError(
                    f"invalid REPEAT block header "
                    f"(expected 'REPEAT <count> {{'): {line!r}"
                )

            if _selection_pattern.fullmatch(line):
                body, line_index, closing_line = expand_block_recursive(
                    line_index, line
                )
                assert closing_line is not None
                expanded.append(raw_line)
                expanded.extend(body)
                expanded.append(closing_line)
                continue

            expanded.append(raw_line)

        if enclosing_block_header is not None:
            raise ValueError(f"unclosed block: {enclosing_block_header!r}")
        return expanded, line_index, None

    expanded, _, _ = expand_block_recursive(0, None)
    return "\n".join(expanded)


def _strip_preselect_directives(
    stim_text: str,
) -> tuple[str, list[tuple[list[tuple[int, bool]], bool]]]:
    clean_lines: list[str] = []
    requires: list[tuple[list[tuple[int, bool]], bool]] = []
    measurement_count = 0
    in_select = False

    for raw_line in stim_text.splitlines():
        line = raw_line.partition("#")[0].strip()
        if _selection_pattern.fullmatch(line):
            if in_select:
                raise ValueError("nested SELECT blocks are not supported")
            in_select = True
            continue
        if line == "}" and in_select:
            in_select = False
            continue
        parts = split_stim_instruction(raw_line)
        if parts is not None and parts.opcode == "REQUIRE":
            if not in_select:
                raise ValueError("REQUIRE must be inside a SELECT block")
            relative_requires: list[tuple[int, bool]] = []
            constant_parity = False
            target_count = 0
            for target in parts.targets.split():
                target_count += 1
                if target in {"0", "1"}:
                    constant_parity ^= target == "1"
                    continue
                match = _require_target_pattern.fullmatch(target)
                if match is None:
                    raise ValueError(f"invalid REQUIRE target: {target!r}")
                offset = int(match.group(2))
                if offset < 1:
                    raise ValueError("REQUIRE target offset must be at least 1")
                relative_requires.append((offset, match.group(1) == "!"))
            if target_count == 0:
                raise ValueError("REQUIRE needs at least one target")
            require: list[tuple[int, bool]] = []
            for offset, negated in relative_requires:
                if offset > measurement_count:
                    raise ValueError(
                        f"REQUIRE target rec[-{offset}] precedes the circuit's "
                        f"{measurement_count} measurement(s)"
                    )
                require.append((measurement_count - offset, negated))
            requires.append((require, constant_parity))
            continue
        clean_lines.append(raw_line)
        if line and not line.startswith("#"):
            try:
                measurement_count += instruction_num_measurements(raw_line)
            except IndexError:
                pass

    if in_select:
        raise ValueError("unclosed SELECT block")

    return "\n".join(clean_lines), requires


def _require_is_satisfied(
    candidate: ShotSample, require: tuple[list[tuple[int, bool]], bool]
) -> bool:
    targets, constant_parity = require
    indices: set[int] = set()
    parity = constant_parity
    for index, negated in targets:
        indices.symmetric_difference_update([index])
        parity ^= negated
    outcomes = candidate.outcomes.data
    loss_mask = candidate.loss_mask
    loss_data = loss_mask.data
    for index in indices:
        mask = 1 << (7 - (index & 7))
        if loss_mask.size and loss_data[index >> 3] & mask:
            return False
        parity ^= bool(outcomes[index >> 3] & mask)
    return not parity


def _sample_stim_text(
    stim_text: str,
    shots: int,
    seed: int | None,
    simulator: Simulator | str = Simulator.qdk,
) -> list[str]:
    """Return one hex record per shot, followed by a loss mask when present."""
    stim_text = _expand_repeat_blocks(stim_text)
    stim_text, requirements = _strip_preselect_directives(stim_text)
    sampler = compile_sampler(stim_text, seed, simulator)

    samples: list[ShotSample] = []
    consecutive_failures = 0
    while len(samples) < shots:
        candidates = sampler.sample(shots - len(samples))
        for candidate in candidates:
            if all(
                _require_is_satisfied(candidate, require) for require in requirements
            ):
                samples.append(candidate)
                consecutive_failures = 0
            else:
                consecutive_failures += 1
                if consecutive_failures >= DEFAULT_MAX_PRESELECT_ATTEMPTS:
                    raise RuntimeError(
                        f"PRESELECT requirements were not satisfied after "
                        f"{DEFAULT_MAX_PRESELECT_ATTEMPTS} attempts"
                    )

    results: list[str] = []
    for shot in samples:
        record = "0x" + shot.outcomes.data.hex()
        if shot.HasField("loss_mask") and shot.loss_mask.size:
            record += " 0x" + shot.loss_mask.data.hex()
        results.append(record)
    return results


def _compile_deq_to_stim_and_bin(
    deq_files: tuple[str, ...],
    tmpdir: str,
    *,
    program: str,
    jit: str | None,
    jobs: int,
    plugin: list[str] | None,
    mako: list[str] | None,
    skip_mako_warning: bool,
    loss_model: str | None = None,
) -> tuple[str, str]:
    """Compile .deq files into a .stim circuit and .deq.bin.

    Returns ``(stim_path, bin_path)``.
    """
    jit_out = os.path.join(tmpdir, "library.deq.jit")
    bin_out = os.path.join(tmpdir, "library.deq.bin")

    captured = io.StringIO()
    with redirect_stdout(captured):
        if jit is not None:
            if loss_model is not None:
                raise ValueError(
                    "--loss-model cannot be combined with --jit; "
                    "the loss model is already compiled into the JIT library"
                )
            merged = load_deq_files(
                deq_files,
                mako=mako,
                skip_mako_warning=skip_mako_warning,
            )

            with open(jit, "rb") as f:
                jit_library = jit_pb.JitLibrary.FromString(f.read())

            jit_names = {gt.base.name for gt in jit_library.gadget_types}
            deq_gadget_names = {
                d.name for d in merged.definitions if isinstance(d, GadgetDefinition)
                and not is_private(d.decorators)
            }
            missing = deq_gadget_names - jit_names
            if missing:
                raise ValueError(
                    f"Gadget(s) defined in .deq but missing from "
                    f"{jit!r}: {sorted(missing)}. "
                    f"The .deq.jit file may be stale — "
                    f"rebuild with transpile."
                )

            jit_compile_program_to_file(jit_library, merged, jit_out, program=program)
            compile_(jit_out, out=bin_out)
        else:
            transpile(
                *deq_files,
                out=jit_out,
                program=program,
                jobs=jobs,
                plugin=plugin,
                mako=mako,
                skip_mako_warning=skip_mako_warning,
                loss_model=loss_model or "neutral-atom",
            )
            compile_(jit_out, out=bin_out)

    summary = captured.getvalue()
    if summary:
        print(summary, end="", file=sys.stderr)

    stim_out = os.path.join(tmpdir, "library.stim")
    if not os.path.exists(stim_out):
        raise FileNotFoundError(
            f"Expected Stim circuit at {stim_out} — "
            f"does the PROGRAM '{program}' produce a .stim file?"
        )
    return stim_out, bin_out


@arguably.command
def sample(
    *files: str,
    program: str | None = None,
    shots: int = 1,
    seed: int | None = None,
    #: circuit simulator backend
    simulator: Simulator = Simulator.qdk,
    noiseless: bool = False,
    interpret: bool = False,
    verbose: bool = False,
    #: path to a pre-compiled .deq.bin file for --interpret with .stim input
    bin_: str | None = None,
    #: path to a pre-compiled .deq.jit file; with .deq input skips
    #: gadget-type construction; with .stim input enables --interpret
    jit: str | None = None,
    #: number of parallel worker processes for JIT transpilation
    jobs: int = max((os.cpu_count() or 1) - 2, 1),
    #: register an external check plugin from a .py file
    plugin: list[str] | None = None,
    #: Mako variable definitions, each as key=value
    mako: list[str] | None = None,
    #: suppress the interactive Mako safety prompt
    skip_mako_warning: bool = False,
    #: physical loss model for .deq input: built-in name or .py file; cannot
    #: be combined with --jit
    loss_model: str | None = None,
) -> list[str] | list[tuple[str, str]]:
    """Sample measurement outcomes from a .stim circuit or .deq source.

    Each output line contains measurement hex and, for loss-bearing shots, a
    second hex loss mask. A set mask bit means the corresponding zero outcome
    is only a placeholder. ``--interpret`` shows affected values as unknown;
    it does not decode or perform loss imputation.

    **Input dispatch by file extension:**

    - ``.stim`` — sample directly from the Stim circuit.
    - ``.deq`` — transpile and compile first, then sample from the
      generated ``.stim`` circuit.  Requires ``--program``.
    - ``.deq`` + ``--jit PATH`` — load a pre-compiled JIT library and
      only recompile the PROGRAM block (fast iteration).

    **Flags:**

        - ``--simulator qdk`` (default) compiles once with ``qdk.stim`` and
            samples the resulting QIR. ``MPAD`` and the two heralded channels
            not fully supported by QDK 1.32 are lowered to equivalent circuits.
        - ``--simulator stim`` uses Stim's compiled measurement sampler.
        - ``--noiseless`` strips noise instructions before sampling.
    - ``--interpret`` interprets syndromes and readouts after sampling.
      Auto-available for ``.deq`` input (binary compiled internally).
      For ``.stim`` input, requires ``--bin`` or ``--jit`` to provide
      the compiled library for interpretation.
    - ``--verbose`` shows per-gadget breakdown (with ``--interpret``).

    Examples::

        deq sample circuit.stim --shots 10
        deq sample circuit.stim --noiseless --shots 10
        deq sample circuit.deq --program Sim --noiseless --interpret
        deq sample circuit.stim --interpret --bin circuit.deq.bin
        deq sample circuit.stim --interpret --jit circuit.deq.jit
    """
    if not files:
        raise ValueError("at least one input file is required")

    is_stim = files[0].endswith(".stim")

    if is_stim:
        if loss_model is not None:
            raise ValueError("--loss-model is only valid for .deq input")
        if len(files) > 1:
            raise ValueError("only one .stim file can be given")
        stim_file = files[0]

        with open(stim_file, encoding="utf-8") as f:
            stim_text = f.read()

        if noiseless:
            stim_text = _strip_noise_text(stim_text)

        hex_samples = _sample_stim_text(stim_text, shots, seed, simulator)

        if interpret:
            library = _load_library_for_eval(bin_=bin_, jit=jit)
            results_eval: list[tuple[str, str]] = []
            for i, hex_meas in enumerate(hex_samples):
                if verbose and i > 0:
                    print()
                results_eval.append(
                    interpret_measurements(library, hex_meas, verbose=verbose)
                )
            return results_eval

        for h in hex_samples:
            print(h)
        return hex_samples

    # .deq input — compile first
    if program is None:
        raise ValueError("--program is required for .deq input files")

    with tempfile.TemporaryDirectory() as tmpdir:
        stim_path, bin_path = _compile_deq_to_stim_and_bin(
            files,
            tmpdir,
            program=program,
            jit=jit,
            jobs=jobs,
            plugin=plugin,
            mako=mako,
            skip_mako_warning=skip_mako_warning,
            loss_model=loss_model,
        )

        with open(stim_path, encoding="utf-8") as f:
            stim_text = f.read()

        if noiseless:
            stim_text = _strip_noise_text(stim_text)

        hex_samples = _sample_stim_text(stim_text, shots, seed, simulator)

        if interpret:
            with open(bin_path, "rb") as f:
                library = pb.Library.FromString(f.read())

            results_eval = []
            for i, hex_meas in enumerate(hex_samples):
                if verbose and i > 0:
                    print()
                results_eval.append(
                    interpret_measurements(library, hex_meas, verbose=verbose)
                )
            return results_eval

        for h in hex_samples:
            print(h)
        return hex_samples


def _load_library_for_eval(*, bin_: str | None, jit: str | None) -> pb.Library:
    """Load a Library for evaluation from --bin or --jit."""
    if bin_ is not None:
        with open(bin_, "rb") as f:
            return pb.Library.FromString(f.read())

    if jit is not None:
        from deq.compiler.jit_compiler import static_jit_compiler

        with open(jit, "rb") as f:
            jit_library = jit_pb.JitLibrary.FromString(f.read())
        if not jit_library.program:
            raise ValueError(
                f"No program found in {jit}. "
                f"Use transpile with --program to embed one."
            )
        deq_bin = static_jit_compiler(jit_library)
        return deq_bin

    raise ValueError(
        "--interpret with .stim input requires --bin or --jit "
        "to provide the compiled library"
    )
