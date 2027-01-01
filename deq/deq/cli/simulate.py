# pylint: disable=no-member
#   no-member: protobuf generated classes do not have members detected by pylint
"""End-to-end logical error rate simulation from .deq files.

Pipeline stages:

1. Build JIT library and compile program  (.deq → .deq.jit + .stim)
2. Compile a static binary unless using jit-static (.deq.jit → .deq.bin)
3. Run deq_runtime server to evaluate LER (.deq.bin + .stim → results)

Usage example::

    deq simulate ler path/to/*.deq \\
        --program MemoryExperiment --shots 10000 --errors 100
"""

import json
import os
import re
import secrets
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import dataclass

import arguably
from google.protobuf.json_format import MessageToDict

from deq.circuit.body_validation import is_private
from deqagram import (
    CodeDefinition,
    ComposeDefinition,
    GadgetDefinition,
)
from deq.proto import simulator_pb2 as simulator_pb
from deq.defaults import (
    DEFAULT_RAYON_NUM_THREADS,
    DEFAULT_TIMEOUT,
    DEFAULT_TOKIO_WORKER_THREADS,
)
from deq.transpiler.loss.api import QdkLossConfig

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


_SIMULATION_COMPLETE = "Simulation Complete"


def _compile_static_binary(jit_path: str, bin_path: str, *, compact: bool) -> None:
    from deq.compiler.jit_compiler import static_jit_compiler
    from deq.proto.deq_jit_pb2 import JitLibrary

    with open(jit_path, "rb") as source:
        library = JitLibrary.FromString(source.read())
    compiled = static_jit_compiler(library, compact=compact)
    with open(bin_path, "wb") as output:
        output.write(compiled.SerializeToString())


def _parse_server_output(text: str) -> dict[str, int | float]:
    """Extract statistics from the Rust server's summary output."""
    result: dict[str, int | float] = {}
    m = re.search(r"Shots:\s+(\d+)/(\d+)", text)
    if m:
        result["shots"] = int(m.group(1))
    m = re.search(r"Logical errors:\s+(\d+)/(\d+)", text)
    if m:
        result["logical_errors"] = int(m.group(1))
    m = re.search(r"Failed shots:\s+(\d+)", text)
    if m:
        result["failed_shots"] = int(m.group(1))
    m = re.search(r"Uncorrected shots:\s+(\d+)", text)
    if m:
        result["uncorrected_shots"] = int(m.group(1))
    m = re.search(r"\(([\d.eE+\-]+)s per shot\)", text)
    if m:
        result["decode_time_per_shot"] = float(m.group(1))
    m = re.search(r"Retries:\s+(\d+)", text)
    if m:
        result["retries"] = int(m.group(1))
    return result


def _configure_loss_imputation(
    coordinator: str,
    coordinator_config: str | None,
    seed: int | None,
) -> str | None:
    if coordinator not in {"monolithic", "window"} or seed is None:
        return coordinator_config
    try:
        config = (
            json.loads(coordinator_config) if coordinator_config is not None else {}
        )
    except json.JSONDecodeError:
        return coordinator_config
    if not isinstance(config, dict):
        return coordinator_config
    config.setdefault("loss_random_imputation_seed", seed)
    return json.dumps(config, sort_keys=True, separators=(",", ":"))


def _require_stim(simulator: str, sampler: str | None) -> None:
    """Reject Stim sampling up front when ``deq_runtime`` was built without Stim."""
    import deq_runtime

    if deq_runtime.HAS_STIM:
        return
    if simulator == "preselect":
        option = "--simulator preselect"
    elif sampler == "stim":
        option = "--sampler stim"
    else:
        return
    raise ValueError(
        f"{option} needs Stim, but this deq_runtime was built without it "
        "(Windows ARM64 wheels lack Stim); rebuild deq_runtime with "
        "`--features stim` or use the default QDK sampler"
    )


def _batch_trace_path(directory: str, batch_id: int) -> str:
    return os.path.join(directory, f".simulator-trace-{batch_id}.pb")


def _circuit_sampler(
    sampler: str | None, batch_size: int, loss_config: Mapping[str, object] | None
) -> dict[str, object]:
    """The static and jit-static simulators' ``circuit_sampler`` for one batch.

    QDK draws ``batch_size + 1`` shots per refill, as with ``--simulator qdk``,
    and applies the loss model's QDK configuration.
    """
    if sampler == "stim":
        return {"type": "stim"}
    return {"type": "qdk", "batch_size": batch_size + 1, "loss_config": loss_config}


def _merge_simulator_traces(
    batch_directory: str,
    batch_count: int,
    output_path: str,
    expected_shots: int,
) -> None:
    output_parent = os.path.dirname(output_path)
    if output_parent:
        os.makedirs(output_parent, exist_ok=True)
    temporary_output = f"{output_path}.tmp-{os.getpid()}"
    merged_shots = 0
    try:
        with open(temporary_output, "wb") as output_file:
            for batch_id in range(batch_count):
                with open(
                    _batch_trace_path(batch_directory, batch_id), "rb"
                ) as batch_file:
                    batch = simulator_pb.SimulatorTrace.FromString(batch_file.read())
                for record in batch.shots:
                    record.shot = merged_shots
                    merged_shots += 1
                output_file.write(batch.SerializeToString())
        if merged_shots != expected_shots:
            raise RuntimeError(
                "a simulator trace was requested, but the simulator "
                f"returned {merged_shots} records for {expected_shots} shots"
            )
        os.replace(temporary_output, output_path)
    finally:
        if os.path.exists(temporary_output):
            os.remove(temporary_output)


# ---------------------------------------------------------------------------
# Main CLI command
# ---------------------------------------------------------------------------


@dataclass
class _LerResult:
    """Accumulated result across batches."""

    shots: int = 0
    logical_errors: int = 0
    failed_shots: int = 0
    #: shots with windows on which the decoder gave up, such as at a deadline
    uncorrected_shots: int = 0
    decode_time_total: float = 0.0
    retries: int = 0

    @property
    def retained_shots(self) -> int:
        return self.shots - self.failed_shots

    @property
    def error_rate(self) -> float:
        return (
            self.logical_errors / self.retained_shots
            if self.retained_shots > 0
            else 0.0
        )

    def add_batch(self, batch_result: dict[str, int | float]) -> None:
        batch_shots = int(batch_result.get("shots", 0))
        self.shots += batch_shots
        self.logical_errors += int(batch_result.get("logical_errors", 0))
        self.failed_shots += int(batch_result.get("failed_shots", 0))
        self.uncorrected_shots += int(batch_result.get("uncorrected_shots", 0))
        self.retries += int(batch_result.get("retries", 0))
        self.decode_time_total += float(batch_result.get("decode_time_per_shot", 0.0)) * batch_shots


def _print_ler_report(result: _LerResult, trace_path: str | None = None) -> None:
    print("\n=== Simulation Results ===")
    print(f"  Shots:          {result.shots}")
    print(f"  Logical errors: {result.logical_errors}")
    print(f"  Failed shots:   {result.failed_shots}")
    if result.uncorrected_shots > 0:
        print(f"  Uncorrected:    {result.uncorrected_shots} (the decoder gave up on a part of these shots)")
    if result.retries > 0:
        total = result.retries + result.shots
        pct = 100.0 * result.retries / max(total, 1)
        print(f"  Retries:        {result.retries} ({pct:.2f}%)")
    if result.shots > 0:
        if result.retained_shots:
            print(f"  Error rate:     {result.error_rate:.6e}")
        else:
            print("  Error rate:     unavailable (no successful shots)")
        print(f"  Avg decode:     {result.decode_time_total / result.shots:.6e} s/shot")
    if trace_path is not None:
        print(f"  Simulator trace: {trace_path}")


@arguably.command
def simulate__ler(
    *deq_files: str,
    program: str,
    save: str | None = None,
    shots: int = 100_000,
    errors: int = 100,
    batch_size: int = 100,
    decoder: str = "relay-bp",
    decoder_config: str | None = None,
    gap_decoder: str | None = None,
    gap_decoder_config: str | None = None,
    coordinator: str = "monolithic",
    coordinator_config: str | None = None,
    seed: int | None = None,
    debug_dir: str | None = None,
    jobs: int = max((os.cpu_count() or 1) - 2, 1),
    jit: str | None = None,
    #: decoder loss model: "neutral-atom", "trapped-ion", "none", or a .py
    #: file; with --jit, any stored loss config must match
    loss_model: str | None = None,
    #: JSON object of QDK per-gate loss policies; overrides the decoder model's
    #: simulation config when provided
    simulation_loss_model: str | None = None,
    #: Override the auto-generated .stim file (for debugging)
    stim: str | None = None,
    #: Mako variable definitions, each as key=value
    #: (e.g. --mako d=3 --mako p=0.01); implies --skip-mako-warning
    mako: list[str] | None = None,
    #: suppress the interactive Mako safety prompt
    skip_mako_warning: bool = False,
    #: Write a protobuf containing per-shot hard readouts, optional scores,
    #: and logical-error labels.
    simulator_trace_output: str | None = None,
    #: simulator type: "static" (static controller), "jit-static"
    #: (JIT-controller-driven), "preselect" (retry from gadget start via
    #: Stim's TableauSimulator; needs a deq_runtime built with Stim), or
    #: "qdk" (QDK loss-aware sampling with stabilizer branching for
    #: non-Clifford gates through the Python simulator).
    simulator: str = "static",
    #: circuit sampler of the static and jit-static simulators: "qdk"
    #: (default; QDK's loss-aware stabilizer simulator) or "stim" (Stim's
    #: compiled sampler; needs a deq_runtime built with Stim).
    sampler: str | None = None,
    #: Honor PROGRAM timing and deliver whole-gadget measurements at absolute deadlines.
    strict_timing: bool = False,
    #: Native trace output; requires one worker and a single batch.
    trace: str | None = None,
    #: Register JIT instructions this many seconds before their scheduled measurements.
    registration_lead_seconds: float | None = None,
    #: Maximum wall time per native simulation batch, in seconds.
    timeout: float = DEFAULT_TIMEOUT,
    #: Sample each batch from the program's JIT error model with the parallel
    #: ``deq sample --simulator jit`` sampler instead of the circuit sampler.
    #: Needs a timed PROGRAM and the static or jit-static simulator;
    #: ``ASSERT_EQ`` values serve as the noiseless reference, so they must be
    #: correct.
    fast_dem: bool = False,
    #: With ``--fast-dem``, sample every random measurement and logical readout
    #: as 0 apart from errors (``deq sample --fixed-gauge``), so that assertions
    #: hold for programs whose Pauli corrections are left to post-processing.
    fixed_gauge: bool = False,
) -> None:
    """
    Run logical error rate simulation from .deq files.

    End-to-end pipeline: build JIT library, compile program, build simulator,
    then run deq_runtime to evaluate the logical error rate.

    Intermediate files (``.deq.jit``, ``.stim``, and ``.deq.bin`` for static controllers) are placed
    in a temporary directory by default and cleaned up after the simulation.
    Pass ``--save DIR`` to persist them for inspection or reuse.

    When ``--jit PATH`` is given, the expensive gadget-type construction
    is skipped: the pre-compiled ``.deq.jit`` library is loaded and
    only the PROGRAM block is recompiled. This is much faster when
    iterating on program structure without changing gadget definitions.

    Example::

        deq simulate ler tests/circuit/repetition_code/*.deq \\
            --program MemoryExperiment --shots 10000

        deq simulate ler circuit.deq --program Sim --save ./output

    Args:
        deq_files: One or more .deq files containing CODE, GADGET,
            COMPOSE, and PROGRAM definitions.
        program: Name of the PROGRAM to simulate (e.g. "MemoryExperiment").
        save: Directory to persist intermediate files (.deq.jit, .stim,
            .deq.bin). When omitted, files are placed in a temporary
            directory and cleaned up automatically.
        shots: Maximum total shots across all batches.
        errors: Target number of logical errors (stop early once reached).
        batch_size: Shots per batch.
        decoder: Decoder to use (default: relay-bp).
        decoder_config: JSON string with decoder configuration
            (e.g. '{"cluster_node_limit": 100}').
        gap_decoder: Optional decoder for forced-gap alternatives. Omitted gap
            options reuse the hard decoder and its configuration.
        gap_decoder_config: JSON config for the gap decoder. Without a type,
            this creates a separate instance of the hard decoder's type.
            Both instances share the hard decoder's thread pool; ``parallel``
            is accepted only in ``decoder_config``.
        coordinator: Coordinator type: "monolithic" or "window".
        coordinator_config: JSON string with coordinator configuration
            (e.g. '{"buffer_radius": 2, "lookahead_radius": 0}').
        seed: Random seed of the simulation, by default a new one for each run.
        jobs: Number of parallel worker processes.
        jit: path to a pre-compiled ``.deq.jit`` file to skip transpilation.
        debug_dir: Directory to dump intermediate files for inspection.
        loss_model: Built-in decoder loss-model name or path to a Python model.
        simulation_loss_model: Optional QDK-only JSON config override. When
            omitted, QDK sampling uses the decoder loss model's configuration.
        simulator_trace_output: Optional protobuf file for per-shot hard
            readouts, optional scores, and logical-error labels.
        sampler: Circuit sampler of the static and jit-static simulators:
            ``qdk`` (default) samples the exported Stim-format circuit with
            QDK and the loss model's QDK configuration; ``stim`` uses Stim's
            compiled sampler instead.
    """
    import tempfile
    import shutil
    from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
    from multiprocessing import get_context
    from tqdm import tqdm

    from deq.transpiler.jit_library_builder import build_jit_library
    from deq.transpiler.loss import create_loss_model
    from deq.cli.jit import compile_program_for_jit, iter_program_stim
    from deq.transpiler.jit_transpiler import flatten_body
    from deq.transpiler.jit_annotate import expand_compose_circuit
    from deq.cli.util import load_deq_files
    from deq.circuit.parser import DefinitionIndex
    import deq.proto.deq_jit_pb2 as jit_pb

    if not deq_files:
        raise ValueError("At least one .deq file is required")
    import math
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be positive and finite")
    if strict_timing and simulator not in ("static", "jit-static"):
        raise ValueError("timed simulation currently supports static and jit-static")
    if fast_dem and (simulator not in ("static", "jit-static") or stim is not None):
        raise ValueError("--fast-dem samples for the static or jit-static simulator without --stim")
    if sampler not in (None, "qdk", "stim"):
        raise ValueError(f"--sampler must be qdk or stim, got {sampler!r}")
    if sampler is not None and (fast_dem or simulator not in ("static", "jit-static")):
        raise ValueError(
            "--sampler selects the circuit sampler of the static and jit-static "
            "simulators and cannot be combined with --fast-dem"
        )
    _require_stim(simulator, sampler)
    if fixed_gauge and not fast_dem:
        raise ValueError("--fixed-gauge requires --fast-dem")
    if trace is not None and (jobs != 1 or batch_size < shots):
        raise ValueError("--trace requires --jobs 1 and --batch-size at least --shots")
    if registration_lead_seconds is not None and (
        not strict_timing or simulator not in ("static", "jit-static")
    ):
        raise ValueError("registration lead requires strict-timing static or jit-static")
    if gap_decoder_config is not None:
        gap_config = json.loads(gap_decoder_config)
        if not isinstance(gap_config, dict):
            raise ValueError("gap_decoder_config must be a JSON object")
        if "parallel" in gap_config:
            raise ValueError(
                "gap decoder configuration must not contain 'parallel'; "
                "set the shared thread pool size in --decoder-config"
            )
        if "pools" in gap_config:
            raise ValueError(
                "gap decoder configuration must not contain 'pools'; "
                "configure shared pools in --decoder-config"
            )
    simulation_loss_config = (
        QdkLossConfig.from_json(simulation_loss_model)
        if simulation_loss_model is not None
        else None
    )
    selected_loss_model = (
        create_loss_model(loss_model or "neutral-atom") if jit is None else None
    )
    print("Parsing DEQ files...")
    merged = load_deq_files(
        deq_files, mako=mako, skip_mako_warning=skip_mako_warning
    )

    # Use a temp dir unless --save is given.
    tmpdir_ctx = tempfile.TemporaryDirectory() if save is None else None
    out = save if save is not None else tmpdir_ctx.__enter__()  # type: ignore[union-attr]
    next_batch_id = 0
    try:
        os.makedirs(out, exist_ok=True)

        if debug_dir is not None:
            os.makedirs(debug_dir, exist_ok=True)

        programs = DefinitionIndex.from_file(merged).programs
        if program not in programs:
            available = list(programs.keys())
            raise ValueError(f"Program '{program}' not found. Available: {available}")

        program_def = programs[program]

        # --- Stage 1+2: Build JIT library and compile program ---
        if jit is not None:
            # Fast path: load pre-compiled JitLibrary, recompile PROGRAM only

            print(f"Loading pre-compiled JIT library from {jit}...")
            with open(jit, "rb") as f:
                jit_library = jit_pb.JitLibrary.FromString(f.read())

            # Private helpers are intentionally absent from the runtime library.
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
        else:
            print("Building JIT library...")
            assert selected_loss_model is not None
            jit_library = build_jit_library(
                merged,
                jobs=jobs,
                loss_model=selected_loss_model,
            )
        del jit_library.program[:]

        # Compile program into JIT instructions
        print("Compiling program...")
        compiled, assertions = compile_program_for_jit(
            jit_library,
            program_def,
            programs,
            codes={
                d.name: d for d in merged.definitions if isinstance(d, CodeDefinition)
            },
        )
        selected_loss_config: QdkLossConfig = _resolve_jit_loss_config(
            jit_library, loss_model if jit is not None else None  # pytestmut: skip[cmp.identity] -- explicit --jit presence gate; identity inversion is an equivalent branch predicate under this CLI contract
        )
        if simulation_loss_config is None:
            simulation_loss_config = selected_loss_config
        del jit_library.program[:]
        for instr, _src in compiled:
            jit_library.program.append(instr)

        jit_path = os.path.join(out, f"{program}.deq.jit")
        with open(jit_path, "wb") as f:
            f.write(jit_library.SerializeToString())
        print(f"  JIT library: {jit_path}")

        # Export .stim circuit for the simulator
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
        stim_path = os.path.join(out, f"{program}.stim")
        assert_path = None
        if fast_dem:
            # The sampler needs no circuit; the assertions judge each shot instead.
            stim_path = ""
            assert_path = os.path.join(out, f"{program}.rhai")
            with open(assert_path, "w", encoding="utf-8") as f:
                f.write(_rhai_assertion_script(assertions, program_def))
            print(f"  Assertions: {assert_path}")
        elif stim is not None:
            # User-provided stim file overrides the auto-generated one
            shutil.copy(stim, stim_path)
            print(f"  Stim circuit (override): {stim_path} (from {stim})")
        else:
            with open(stim_path, "w", encoding="utf-8") as f:
                f.writelines(
                    iter_program_stim(
                        jit_library,
                        gadgets_by_name,
                        gtype_to_name,
                        flatten_body,
                        program_def,
                        [src for _instr, src in compiled],
                        assertions,
                    )
                )
            print(f"  Stim circuit: {stim_path}")

        bin_path = os.path.join(out, f"{program}.deq.bin")
        if simulator != "jit-static":
            # The block coordinator prepares one decoder per gadget type, so it
            # needs the compact library's deduplicated types.
            compact = strict_timing or coordinator == "block"
            # Reclaim the native compiler's allocator arenas before starting sampling.
            with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as compiler:
                compiler.submit(
                    _compile_static_binary, jit_path, bin_path, compact=compact
                ).result()
            print(f"  Static binary: {bin_path}")

        # --- Stage 3: Run deq_runtime ---
        if seed is None:
            # One seed for the errors and for the bits that replace lost measurements.
            seed = secrets.randbits(63)
        print(
            f"\nRunning LER simulation ({shots} max shots, "
            f"target {errors} errors, {jobs} worker(s), seed {seed})..."
        )

        result = _LerResult()
        next_seed = seed
        next_shot = 0
        # All batches share the seed for lost measurements and differ by their shots.
        coordinator_config = _configure_loss_imputation(coordinator, coordinator_config, seed)
        collect_trace = simulator_trace_output is not None
        loss_config = simulation_loss_config.to_json_object()

        pbar = tqdm(
            total=errors,
            unit="err",
            desc="LER",
            bar_format="{desc} {n_fmt}/{total_fmt} [{bar}] {postfix}",
        )
        pbar.set_postfix_str("shots=0 rate=?")

        # Batches launch native subprocesses; threads avoid forking the compiled library.
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            futures = {}

            def _submit_batch() -> bool:
                """Submit one batch if budget remains. Returns True if submitted."""
                nonlocal next_batch_id, next_seed, next_shot
                remaining_shots = (
                    shots - result.shots - sum(f_args[0] for f_args in futures.values())
                )
                if remaining_shots <= 0:
                    return False
                if result.logical_errors >= errors:
                    return False
                this_batch = min(batch_size, remaining_shots)
                if this_batch <= 0:
                    return False
                remaining_errors = errors - result.logical_errors
                batch_trace_output = None
                batch_id = next_batch_id
                if collect_trace:
                    batch_trace_output = _batch_trace_path(out, batch_id)
                next_batch_id += 1
                fut = pool.submit(
                    _run_batch,
                    bin_path=bin_path,
                    stim_path=stim_path,
                    jit_path=jit_path,
                    batch_size=this_batch,
                    max_errors=remaining_errors,
                    decoder=decoder,
                    decoder_config=decoder_config,
                    gap_decoder=gap_decoder,
                    gap_decoder_config=gap_decoder_config,
                    coordinator=coordinator,
                    coordinator_config=coordinator_config,
                    seed=next_seed,
                    debug_dir=debug_dir,
                    simulator=simulator,
                    circuit_sampling=(
                        {"circuit_sampler": _circuit_sampler(sampler, this_batch, loss_config)}
                        if simulator in ("static", "jit-static")
                        else None
                    ),
                    loss_config=loss_config,
                    simulator_trace_output=batch_trace_output,
                    strict_timing=strict_timing,
                    trace=trace,
                    registration_lead_seconds=registration_lead_seconds,
                    timeout=timeout,
                    fast_dem_assertions=assert_path,
                    fixed_gauge=fixed_gauge,
                    first_shot=next_shot,
                )
                next_shot += this_batch
                futures[fut] = (this_batch, batch_trace_output, batch_id)
                next_seed += 1
                return True

            # Prime the pool with initial batches.
            for _ in range(jobs):
                if not _submit_batch():
                    break

            while futures:
                for fut in as_completed(futures):
                    _, batch_trace_output, batch_id = futures.pop(fut)
                    batch_result = fut.result()

                    if batch_trace_output is not None and not os.path.isfile(
                        batch_trace_output
                    ):
                        raise RuntimeError(
                            f"batch {batch_id} did not produce its simulator trace"
                        )

                    result.add_batch(batch_result)

                    pbar.n = min(result.logical_errors, errors)
                    rate_str = (
                        f"{result.error_rate:.2e}" if result.retained_shots else "?"
                    )
                    pbar.set_postfix_str(
                        f"shots={result.shots} failed={result.failed_shots} rate={rate_str}"
                    )
                    pbar.refresh()

                    # Refill: submit a new batch to replace the completed one.
                    _submit_batch()
                    break  # Re-enter as_completed with updated futures dict.

        pbar.close()

        merged_trace_path = None
        if simulator_trace_output is not None:
            merged_trace_path = os.path.abspath(simulator_trace_output)
            _merge_simulator_traces(
                out,
                next_batch_id,
                merged_trace_path,
                result.shots,
            )

        _print_ler_report(result, merged_trace_path)
    finally:
        if simulator_trace_output is not None:
            for batch_id in range(next_batch_id):
                batch_trace_path = _batch_trace_path(out, batch_id)
                if os.path.exists(batch_trace_path):
                    os.remove(batch_trace_path)
        if tmpdir_ctx is not None:
            tmpdir_ctx.cleanup()


def _resolve_jit_loss_config(jit_library, requested_name: str | None):
    """Resolve effective overrides, defaulting legacy JIT artifacts to none."""

    from deq.transpiler.loss import QdkLossConfig, create_loss_model

    metadata = (
        MessageToDict(jit_library.metadata) if jit_library.HasField("metadata") else {}
    )
    has_stored_config = "loss_strategy" in metadata
    stored_config_object = metadata.get("loss_strategy", {})
    if not isinstance(stored_config_object, dict):
        raise ValueError("JIT loss-strategy metadata must be an object")
    stored_config = QdkLossConfig.from_json_object(stored_config_object)
    if (
        has_stored_config
        and requested_name is not None
        and (create_loss_model(requested_name).config != stored_config)
    ):
        raise ValueError(
            f"--loss-model {requested_name!r} does not match precompiled JIT "
            "config; remove the parameter or rebuild the JIT library with that model"
        )
    return stored_config


@arguably.command
def simulate__timing(
    jit: str,
    samples: str,
    *,
    loss_b8: str | None = None,
    shots: int = 0,
    seed: int = 0,
    decoder: str = "mwpm",
    decoder_config: str | None = None,
    coordinator: str = "window",
    coordinator_config: str | None = None,
    untimed: bool = False,
    registration_lead_seconds: float | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    debug_dir: str | None = None,
) -> None:
    """
    Decode a fixed set of offline samples in real time and report lateness.

    Unlike ``simulate ler``, which samples as many shots as needed to reach
    a number of logical errors, this decodes exactly the shots in
    ``samples``, written beforehand by ``deq sample --simulator jit``. The
    runtime simulator only replays them: one runtime process streams the
    program embedded in ``jit`` and the samples from disk, registering
    gadgets ``--registration-lead-seconds`` early and delivering each at its
    PROGRAM completion time, so neither has to fit in memory. Each shot
    reports how late its decoded batches were relative to their scheduled
    completion, and on how many gadgets the decoder gave up, as the decoder
    ``deadline`` does. A shot is a logical error when a decoded readout parity
    differs from its ``ASSERT_EQ`` value stored in the library.

    Example::

        deq sample circuit.deq.jit --simulator jit --b8 samples.b8 --shots 10 --seed 1
        deq simulate timing circuit.deq.jit samples.b8 \\
            --registration-lead-seconds 0.14 --decoder-config '{"parallel": 24}'

    Args:
        jit: .deq.jit library with an embedded, timed program.
        samples: Stim b8 file (or FIFO) from ``deq sample --simulator jit`` for
            this library; a ``.gz`` name is decompressed.
        loss_b8: which of these measurements were lost, as written by
            ``deq sample --loss-b8``. A program that can lose qubits needs it.
        shots: number of shots to decode; 0 decodes every shot in the file.
        seed: seed of the random bits that replace lost measurements.
        decoder: decoder to use.
        decoder_config: JSON decoder configuration.
        coordinator: coordinator type.
        coordinator_config: JSON coordinator configuration.
        untimed: deliver each gadget as soon as it is read instead of at its
            PROGRAM completion time.
        registration_lead_seconds: register gadgets this many seconds
            before their completion.
        timeout: maximum wall time of the runtime process, in seconds.
        debug_dir: directory for the runtime log; a temporary one by default.
    """
    import tempfile

    if shots < 0:
        raise ValueError("shots must be non-negative")
    if registration_lead_seconds is not None and untimed:
        raise ValueError("registration lead requires timed delivery")
    with tempfile.TemporaryDirectory() as temporary:
        directory = debug_dir or temporary
        os.makedirs(directory, exist_ok=True)
        log = os.path.join(directory, "runtime_output.txt")
        if os.path.exists(log):
            os.remove(log)
        batch_result = _run_batch(
            "", "", jit, shots, 0, decoder, decoder_config, coordinator,
            coordinator_config, seed, directory, simulator="jit-static",
            strict_timing=not untimed,
            registration_lead_seconds=registration_lead_seconds,
            timeout=timeout, samples_path=samples, loss_path=loss_b8,
        )
        with open(log, encoding="utf-8") as file:
            for line in file:
                if line.startswith("[stream]"):
                    print(line.rstrip())
    result = _LerResult()
    result.add_batch(batch_result)
    _print_ler_report(result)
    if result.shots < shots:
        raise ValueError(f"{samples} holds {result.shots} shots, fewer than the requested {shots}")


def _rhai_assertion_script(assertions: list[tuple[list[int], bool, str]], program_def: object) -> str:
    """The ``ASSERT_EQ`` checks as a standalone Rhai script, as Stim files embed them."""
    from deq.cli.jit import _render_rhai_assertion_block

    block = _render_rhai_assertion_block(assertions, program_def, include_measurements=False).splitlines()[1:]
    return "\n".join(line.removeprefix("# ").removeprefix("#") for line in block) + "\n"


def _run_batch(
    bin_path: str,
    stim_path: str,
    jit_path: str,
    batch_size: int,
    max_errors: int,
    decoder: str,
    decoder_config: str | None,
    coordinator: str,
    coordinator_config: str | None,
    seed: int | None,
    debug_dir: str | None,
    simulator: str = "static",
    loss_config: dict[str, object] | None = None,
    simulator_trace_output: str | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    gap_decoder: str | None = None,
    gap_decoder_config: str | None = None,
    strict_timing: bool = False,
    trace: str | None = None,
    registration_lead_seconds: float | None = None,
    samples_path: str | None = None,
    loss_path: str | None = None,
    fast_dem_assertions: str | None = None,
    circuit_sampling: dict[str, object] | None = None,
    fixed_gauge: bool = False,
    first_shot: int = 0,
) -> dict[str, int | float]:
    """Spawn one deq_runtime server process for a batch of shots.

    ``circuit_sampling`` holds simulator configuration entries, such as
    ``circuit_sampler``, that apply only while the simulator samples
    ``stim_path``.
    With ``samples_path``, the jit-static simulator streams the program and
    the samples written by ``deq sample --simulator jit`` instead of sampling ``stim_path``,
    with the loss mask at ``loss_path``.
    With ``fast_dem_assertions``, the batch is first sampled from ``jit_path``
    by the parallel fast-DEM sampler, and the simulator replays those shots,
    judging them by the assertion script at that path.
    The random bits that replace lost measurements depend on
    ``loss_random_imputation_seed``, by default ``seed``, and on the number of the
    shot. Batches that share this seed need their own ``first_shot``.
    """
    coordinator_config = _configure_loss_imputation(
        coordinator,
        coordinator_config,
        seed,
    )
    simulator_config: dict[str, object] = {
        "filepath": stim_path,
        "shots": batch_size,
        "errors": max_errors,
        "first_shot": first_shot,
    }
    if strict_timing:
        simulator_config["strict_timing"] = True
    if registration_lead_seconds is not None:
        simulator_config["registration_lead_seconds"] = registration_lead_seconds
    if seed is not None:
        simulator_config["seed"] = seed
    if simulator_trace_output is not None:
        simulator_config["simulator_trace_output"] = simulator_trace_output
    fast_dem_samples = None
    fast_dem_loss = None
    if fast_dem_assertions is not None:
        import tempfile

        import deq_runtime

        descriptor, fast_dem_samples = tempfile.mkstemp(suffix=".b8", dir=os.path.dirname(jit_path))
        os.close(descriptor)
        descriptor, fast_dem_loss = tempfile.mkstemp(suffix=".loss.b8", dir=os.path.dirname(jit_path))
        os.close(descriptor)
        summary = deq_runtime.sample_jit(
            jit_path,
            fast_dem_samples,
            seed=seed,
            shots=batch_size,
            fixed_gauge=fixed_gauge,
            loss_output=fast_dem_loss,
        )
        del simulator_config["filepath"]
        py_config: dict[str, object] = {"path": fast_dem_samples}
        if summary["loss_measurements"]:
            py_config["loss_path"] = fast_dem_loss
        simulator_config["python_sampler"] = {"sampler": "@b8_sampler", "py_config": py_config}
        simulator_config["logical_assert_filepath"] = fast_dem_assertions
        if simulator == "static":
            simulator_config["program_filepath"] = bin_path
    if samples_path is not None:
        if simulator != "jit-static":
            raise ValueError("streamed samples require the jit-static simulator")
        del simulator_config["filepath"]
        simulator_config["samples_filepath"] = samples_path
        if loss_path is not None:
            simulator_config["loss_filepath"] = loss_path
    if circuit_sampling is not None and "filepath" in simulator_config:
        simulator_config.update(circuit_sampling)
    if simulator == "jit-static":
        simulator_config["jit_library_filepath"] = jit_path
        controller_name = "jit"
        controller_config = {"filepath": jit_path}
        runtime_simulator = simulator
    elif simulator == "qdk":
        simulator_config["sampler"] = "@qdk_sampler"
        simulator_config["py_config"] = {
            "batch_size": batch_size + 1,
            "loss_config": loss_config,
        }
        controller_name = "static"
        controller_config = {"filepath": bin_path}
        runtime_simulator = "python"
    else:
        controller_name = "static"
        controller_config = {"filepath": bin_path}
        runtime_simulator = simulator
    cmd = [
        sys.executable,
        "-m",
        "deq.runtime",
        "server",
        "--addr",
        "[::]:0",
        "--decoder",
        decoder,
        "--coordinator",
        coordinator,
        "--controller",
        controller_name,
        "--controller-config",
        json.dumps(controller_config),
        "--simulator",
        runtime_simulator,
        "--simulator-config",
        json.dumps(simulator_config),
    ]
    if decoder_config is not None:
        cmd += ["--decoder-config", decoder_config]
    if trace is not None:
        cmd += ["--trace", os.path.abspath(trace)]
    if gap_decoder is not None:
        cmd += ["--gap-decoder", gap_decoder]
    if gap_decoder_config is not None:
        cmd += ["--gap-decoder-config", gap_decoder_config]
    if coordinator_config is not None:
        cmd += ["--coordinator-config", coordinator_config]

    runtime_env = os.environ.copy()
    runtime_env.setdefault("TOKIO_WORKER_THREADS", str(DEFAULT_TOKIO_WORKER_THREADS))
    runtime_env.setdefault("RAYON_NUM_THREADS", str(DEFAULT_RAYON_NUM_THREADS))
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=runtime_env,
        )
    finally:
        if fast_dem_samples is not None:
            os.remove(fast_dem_samples)
        if fast_dem_loss is not None:
            os.remove(fast_dem_loss)
    combined = proc.stdout + proc.stderr

    if debug_dir is not None:
        with open(
            os.path.join(debug_dir, "runtime_output.txt"),
            "a",
            encoding="utf-8",
        ) as f:
            f.write(f"--- batch (size={batch_size}, seed={seed}) ---\n")
            f.write(combined)
            f.write("\n")

    if proc.returncode != 0 or _SIMULATION_COMPLETE not in combined:
        # The reason is at the end if shots were decoded before.
        shown = combined if len(combined) <= 2000 else f"{combined[:1000]}\n...\n{combined[-1000:]}"
        raise RuntimeError(f"deq_runtime failed (exit {proc.returncode}):\n{shown}")

    return _parse_server_output(combined)
