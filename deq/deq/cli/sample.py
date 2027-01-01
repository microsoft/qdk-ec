# pylint: disable=no-member,import-outside-toplevel,too-many-return-statements
#   no-member: protobuf generated classes do not have members detected by pylint
#   import-outside-toplevel: optional backends and compilation paths are loaded lazily
"""Unified sampling command.

Samples measurement outcomes from ``.stim`` circuits or ``.deq`` source
files.  When given ``.deq`` input, the file is first compiled through
the JIT transpiler and static compiler to produce a ``.stim`` circuit.
With ``--simulator jit``, ``.deq.jit`` programs (or ``.deq`` sources) are
instead sampled from their JIT error model by the streaming runtime sampler.

Examples::

    # Sample directly with the portable QDK backend (default)
    deq sample circuit.stim --shots 10

    # Use Stim's faster native sampler (requires the deq[stim] extra)
    deq sample circuit.stim --simulator stim --shots 10

    # Compile .deq, strip noise, sample, and interpret syndromes
    deq sample circuit.deq --program MyProg --noiseless --interpret --shots 5

    # Fast recompilation with a pre-compiled JIT library
    deq sample circuit.deq --program MyProg --jit lib.deq.jit --noiseless --interpret

    # Sample from a .stim file and interpret against a .deq.bin
    deq sample circuit.stim --interpret --bin circuit.deq.bin --shots 5

    # Stream samples of a large program to a Stim b8 file
    deq sample circuit.deq.jit.gz --simulator jit --b8 samples.b8 --seed 1
"""

import gzip
import io
import json
import os
import re
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from contextlib import redirect_stdout

import arguably

import deq.proto.deq_bin_pb2 as pb
import deq.proto.deq_jit_pb2 as jit_pb
from deq.noise import strip_noise as _strip_noise_text
from deq.cli.interpret import interpret_measurements
from deq.cli.jit import transpile, compile_, jit_compile_program_to_file
from deq.cli.simulate import _resolve_jit_loss_config
from deq.sampler import JitCompiledSampler, ShotSample, Simulator, compile_sampler
from deq.cli.util import load_deq_files
from deq.circuit.body_validation import is_private
from deqagram import GadgetDefinition
from deq.defaults import DEFAULT_MAX_PRESELECT_ATTEMPTS
from deq.transpiler.circuits.metadata import (
    circuit_num_measurements,
    instruction_num_measurements,
    repeat_block_count,
    split_stim_instruction,
)

_require_target_pattern = re.compile(r"(!?)rec\[-(\d+)\]")
_B8_BIT_REVERSE = bytes(int(f"{value:08b}"[::-1], 2) for value in range(256))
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
    unresolved_instruction: str | None = None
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
            if unresolved_instruction is not None:
                raise ValueError(
                    "cannot resolve REQUIRE targets after unrecognized "
                    f"instruction {unresolved_instruction!r}"
                )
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
            except ValueError:
                if parts is None:
                    raise
                unresolved_instruction = line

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
    samples, _ = _sample_stim_shots(stim_text, shots, seed, simulator)
    return [_shot_to_hex(shot) for shot in samples]


def _shot_to_hex(shot: ShotSample) -> str:
    record = "0x" + shot.outcomes.data.hex()
    if shot.HasField("loss_mask") and shot.loss_mask.size:
        record += " 0x" + shot.loss_mask.data.hex()
    return record


def _sample_stim_shots(
    stim_text: str,
    shots: int,
    seed: int | None,
    simulator: Simulator | str = Simulator.qdk,
    loss_config: Mapping[str, str] | None = None,
) -> tuple[list[ShotSample], int]:
    """Sample physical records, retaining loss flags through preselection.

    Returns the accepted shots and the number of measurements per shot.
    """
    stim_text = _expand_repeat_blocks(stim_text)
    stim_text, requirements = _strip_preselect_directives(stim_text)
    sampler = compile_sampler(stim_text, seed, simulator, loss_config)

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

    return samples, circuit_num_measurements(stim_text)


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
    jit_out = _compile_deq_to_jit(
        deq_files,
        tmpdir,
        program=program,
        jit=jit,
        jobs=jobs,
        plugin=plugin,
        mako=mako,
        skip_mako_warning=skip_mako_warning,
        loss_model=loss_model,
    )
    bin_out = os.path.join(tmpdir, "library.deq.bin")
    _quietly(lambda: compile_(jit_out, out=bin_out))

    stim_out = os.path.join(tmpdir, "library.stim")
    if not os.path.exists(stim_out):
        raise FileNotFoundError(
            f"Expected Stim circuit at {stim_out} — "
            f"does the PROGRAM '{program}' produce a .stim file?"
        )
    return stim_out, bin_out


def _quietly(action: Callable[[], object]) -> None:
    """Run ``action`` with its stdout summary redirected to stderr."""
    captured = io.StringIO()
    with redirect_stdout(captured):
        action()
    summary = captured.getvalue()
    if summary:
        print(summary, end="", file=sys.stderr)


def _compile_deq_to_jit(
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
) -> str:
    """Compile .deq files into a .deq.jit library with an embedded program."""
    jit_out = os.path.join(tmpdir, "library.deq.jit")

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

            jit_library = _read_jit_library(jit)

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

    summary = captured.getvalue()
    if summary:
        print(summary, end="", file=sys.stderr)
    return jit_out


@arguably.command
def sample(
    *files: str,
    program: str | None = None,
    shots: int = 1,
    seed: int | None = None,
    #: sampling backend: qdk (default), stim, or jit
    simulator: Simulator | None = None,
    noiseless: bool = False,
    interpret: bool = False,
    verbose: bool = False,
    #: path to a pre-compiled .deq.bin file for --interpret with .stim input
    bin_: str | None = None,
    #: path to a pre-compiled .deq.jit file; with .deq input skips
    #: gadget-type construction; with .stim input enables --interpret
    jit: str | None = None,
    #: number of parallel worker processes for JIT transpilation; with
    #: --simulator jit, also the sampling and compression threads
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
    #: deprecated alias of --simulator jit
    fast_dem: bool = False,
    #: write the samples to this file in Stim's b8 format instead of printing
    #: hex strings; a .gz name gzip-compresses it
    b8: str | None = None,
    #: with --simulator jit and --b8, also write which measurements were lost to
    #: this file in Stim's b8 format (a .gz name gzip-compresses it)
    loss_b8: str | None = None,
    #: with --simulator jit, set measurements and readouts left free by the
    #: checks and assertions to 0 instead of random bits
    fixed_gauge: bool = False,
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
    - ``.deq.jit`` or ``.deq.jit.gz`` — requires ``--simulator jit``; the
      library must embed a program (``deq transpile --program``).

    **Flags:**

    - ``--simulator qdk`` (default) compiles once with ``qdk.stim`` and
      samples the resulting QIR. ``MPAD`` and the two heralded channels
      not fully supported by QDK 1.32 are lowered to equivalent circuits.
      For ``.deq`` input, QDK applies the gate loss policies of the compiled
      loss model (``--loss-model``, or the one stored in ``--jit``), as
      ``deq simulate ler`` does.
    - ``--simulator stim`` uses Stim's compiled measurement sampler and
      requires the optional ``stim`` package (``pip install 'deq[stim]'``).
    - ``--noiseless`` strips noise instructions before sampling.
    - ``--interpret`` interprets syndromes and readouts after sampling.
      Auto-available for ``.deq`` input (binary compiled internally).
      For ``.stim`` input, requires ``--bin`` or ``--jit`` to provide
      the compiled library for interpretation.
    - ``--verbose`` shows per-gadget breakdown (with ``--interpret``).
    - ``--b8 PATH`` writes all shots to ``PATH`` in Stim's ``b8`` format
      (measurements in order, eight per byte with the first in the least
      significant bit, each shot padded to a whole byte) and prints a JSON
      summary instead of hex strings. A ``PATH`` ending in ``.gz`` is
      gzip-compressed while it is written. Loss-bearing shots are rejected
      because ``b8`` cannot carry loss flags; use hex output to preserve them,
      or ``--loss-b8`` with ``--simulator jit``, which rejects any program that
      can lose qubits before it samples.
    - ``--loss-b8 PATH`` (with ``--simulator jit --b8``) writes which
      measurements were lost, in the same format. Lost measurements are 0 in
      the ``--b8`` file.
    - ``--simulator jit`` samples from the gadgets' JIT error rows instead
      of simulating the circuit (``deq.sampler.JitCompiledSampler``). Each
      gadget's measurements are solved from the sampled check flips, so the
      cost per gadget is independent of the program size. With ``--b8``, the
      program is read and the samples are written incrementally, so memory
      stays bounded for programs far larger than RAM. It does not accept
      ``.stim`` input, ``--noiseless``, or ``--bin``.
    - ``--fast-dem`` is a deprecated alias of ``--simulator jit``; it prints
      a deprecation warning on stderr and cannot be combined with another
      ``--simulator``.
    - ``--fixed-gauge`` (with ``--simulator jit``) sets every measurement and
      logical readout left free by the checks and assertions to 0 instead of
      a random bit. Errors, and hence detection events and logical errors,
      are unchanged for a given seed, but the shots come from one branch of
      the free outcomes. Raw measurements then repeat across rounds, so
      ``--b8 samples.b8.gz`` compresses them by more than an order of
      magnitude; random free bits are incompressible.

    **Limitation of** ``--simulator jit``: no stabilizer simulation is run, so
    the reference frame comes from the program. Logical readouts take the
    values fixed by its ``ASSERT_EQ`` statements or by the checks, and are
    uniform random otherwise. An incorrect assertion therefore produces samples
    that no circuit could produce; compare against circuit sampling
    (``--simulator qdk`` or ``stim``) or check the assertions with ``deq
    simulate ler`` on a small instance first. Qubit loss is approximate: which
    measurements are lost is exact, but each Pauli error that a loss may cause
    happens with probability 1/2, whatever the state of the lost qubit.

    Examples::

        deq sample circuit.stim --shots 10
        deq sample circuit.stim --noiseless --shots 10
        deq sample circuit.deq --program Sim --noiseless --interpret
        deq sample circuit.stim --interpret --bin circuit.deq.bin
        deq sample circuit.stim --interpret --jit circuit.deq.jit
        deq sample circuit.deq.jit.gz --simulator jit --b8 samples.b8 --seed 1
        deq sample circuit.deq.jit.gz --simulator jit --fixed-gauge --b8 samples.b8.gz
    """
    if not files:
        raise ValueError("at least one input file is required")
    if interpret and b8 is not None:
        raise ValueError("--interpret cannot be combined with --b8")
    simulator = _resolve_simulator(simulator, fast_dem=fast_dem)
    if fixed_gauge and simulator is not Simulator.jit:
        raise ValueError("--fixed-gauge requires --simulator jit")
    if loss_b8 is not None and (simulator is not Simulator.jit or b8 is None):
        raise ValueError("--loss-b8 requires --simulator jit and --b8")

    if simulator is Simulator.jit:
        return _sample_jit(
            files,
            program=program,
            shots=shots,
            seed=seed,
            noiseless=noiseless,
            interpret=interpret,
            verbose=verbose,
            bin_=bin_,
            jit=jit,
            jobs=jobs,
            plugin=plugin,
            mako=mako,
            skip_mako_warning=skip_mako_warning,
            loss_model=loss_model,
            b8=b8,
            loss_b8=loss_b8,
            fixed_gauge=fixed_gauge,
        )

    if _is_jit_library_path(files[0]):
        raise ValueError(
            f"{files[0]!r} is a JIT library; sample it with --simulator jit"
        )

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

        samples, measurement_count = _sample_stim_shots(
            stim_text, shots, seed, simulator
        )
        return _report_samples(
            samples,
            measurement_count=measurement_count,
            b8=b8,
            interpret=interpret,
            verbose=verbose,
            load_library=lambda: _load_library_for_eval(bin_=bin_, jit=jit),
        )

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

        loss_config = _resolve_jit_loss_config(
            _read_jit_library(os.path.join(tmpdir, "library.deq.jit")), None
        ).to_json_object()
        samples, measurement_count = _sample_stim_shots(
            stim_text, shots, seed, simulator, loss_config
        )
        return _report_samples(
            samples,
            measurement_count=measurement_count,
            b8=b8,
            interpret=interpret,
            verbose=verbose,
            load_library=lambda: _load_library_for_eval(bin_=bin_path, jit=None),
        )


def _resolve_simulator(
    simulator: Simulator | str | None, *, fast_dem: bool
) -> Simulator:
    """Map the deprecated ``--fast-dem`` flag to ``--simulator jit``."""
    if not fast_dem:
        return Simulator.qdk if simulator is None else Simulator(simulator)
    if simulator is not None and Simulator(simulator) is not Simulator.jit:
        raise ValueError(
            "--fast-dem is a deprecated alias of --simulator jit and cannot be "
            f"combined with --simulator {Simulator(simulator).value}"
        )
    print(
        "Warning: --fast-dem is deprecated; use --simulator jit instead.",
        file=sys.stderr,
    )
    return Simulator.jit


def _is_jit_library_path(path: str) -> bool:
    return path.endswith((".deq.jit", ".deq.jit.gz"))


def _sample_jit(
    files: tuple[str, ...],
    *,
    program: str | None,
    shots: int,
    seed: int | None,
    noiseless: bool,
    interpret: bool,
    verbose: bool,
    bin_: str | None,
    jit: str | None,
    jobs: int,
    plugin: list[str] | None,
    mako: list[str] | None,
    skip_mako_warning: bool,
    loss_model: str | None,
    b8: str | None,
    loss_b8: str | None,
    fixed_gauge: bool,
) -> list[str] | list[tuple[str, str]]:
    if noiseless:
        raise ValueError(
            "--noiseless cannot be combined with --simulator jit, which samples "
            "the JIT error model"
        )
    if bin_ is not None:
        raise ValueError("--bin cannot be combined with --simulator jit")
    if files[0].endswith(".stim"):
        raise ValueError("--simulator jit samples .deq.jit or .deq input, not .stim")

    if _is_jit_library_path(files[0]):
        if len(files) > 1:
            raise ValueError("only one .deq.jit file can be given")
        if program is not None or jit is not None or loss_model is not None:
            raise ValueError(
                "--program, --jit, and --loss-model only apply to .deq input; "
                "a .deq.jit library already embeds its program"
            )
        return _sample_jit_library(
            files[0],
            shots=shots,
            seed=seed,
            interpret=interpret,
            verbose=verbose,
            b8=b8,
            loss_b8=loss_b8,
            fixed_gauge=fixed_gauge,
            jobs=jobs,
        )

    if program is None:
        raise ValueError("--program is required for .deq input files")

    with tempfile.TemporaryDirectory() as tmpdir:
        jit_path = _compile_deq_to_jit(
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
        return _sample_jit_library(
            jit_path,
            shots=shots,
            seed=seed,
            interpret=interpret,
            verbose=verbose,
            b8=b8,
            loss_b8=loss_b8,
            fixed_gauge=fixed_gauge,
            jobs=jobs,
        )


def _sample_jit_library(
    jit_path: str,
    *,
    shots: int,
    seed: int | None,
    interpret: bool,
    verbose: bool,
    b8: str | None,
    loss_b8: str | None,
    fixed_gauge: bool,
    jobs: int,
) -> list[str] | list[tuple[str, str]]:
    sampler = JitCompiledSampler(jit_path, seed, fixed_gauge=fixed_gauge, threads=jobs)
    if b8 is not None:
        print(json.dumps(sampler.sample_to_file(b8, shots, loss_path=loss_b8)))
        return []

    return _print_samples(
        sampler.sample(shots),
        interpret=interpret,
        verbose=verbose,
        load_library=lambda: _load_library_for_eval(bin_=None, jit=jit_path),
    )


def _report_samples(
    samples: Sequence[ShotSample],
    *,
    measurement_count: int,
    b8: str | None,
    interpret: bool,
    verbose: bool,
    load_library: Callable[[], pb.Library],
) -> list[str] | list[tuple[str, str]]:
    """Write loss-free ``b8`` or print loss-preserving hex/interpretations."""
    if b8 is not None:
        if any(shot.loss_mask.size and any(shot.loss_mask.data) for shot in samples):
            raise ValueError(
                "--b8 cannot represent measurement loss; omit --b8 to retain the hex loss mask"
            )
        opener = gzip.open if b8.endswith(".gz") else open
        with opener(b8, "wb") as target:
            for shot in samples:
                target.write(shot.outcomes.data.translate(_B8_BIT_REVERSE))
        print(
            json.dumps(
                {"shots": len(samples), "measurements_per_shot": measurement_count}
            )
        )
        return []
    return _print_samples(
        samples, interpret=interpret, verbose=verbose, load_library=load_library
    )


def _print_samples(
    samples: Sequence[ShotSample],
    *,
    interpret: bool,
    verbose: bool,
    load_library: Callable[[], pb.Library],
) -> list[str] | list[tuple[str, str]]:
    """Print loss-preserving hex records, or their interpretations with ``interpret``."""
    hex_samples = [_shot_to_hex(shot) for shot in samples]
    if interpret:
        library = load_library()
        results_eval: list[tuple[str, str]] = []
        for i, hex_meas in enumerate(hex_samples):
            if verbose and i > 0:
                print()
            results_eval.append(
                interpret_measurements(library, hex_meas, verbose=verbose)
            )
        return results_eval

    for hex_meas in hex_samples:
        print(hex_meas)
    return hex_samples


def _load_library_for_eval(*, bin_: str | None, jit: str | None) -> pb.Library:
    """Load a Library for evaluation from --bin or --jit."""
    if bin_ is not None:
        with open(bin_, "rb") as f:
            return pb.Library.FromString(f.read())

    if jit is not None:
        from deq.compiler.jit_compiler import static_jit_compiler

        jit_library = _read_jit_library(jit)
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


def _read_jit_library(path: str) -> jit_pb.JitLibrary:
    """Read a .deq.jit library, decompressing it when it is gzip-compressed."""
    with open(path, "rb") as f:
        data = f.read()
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    return jit_pb.JitLibrary.FromString(data)
