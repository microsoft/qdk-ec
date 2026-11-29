"""Replay fast-DEM samples of a timed brickwall through the compiled-window decoder.

``prepare`` compiles one brickwall case and draws its physical shots with the
streaming JIT sampler (``deq sample --fast-dem``), so no Stim circuit or
reference simulation is needed. ``run`` replays those shots at the program's
own schedule through the static controller and the ``compiled-window``
coordinator, using the runtime's automatic CPU placement
(``deq-runtime-cli thread-plan``), and reports the readout latency.

Fast-DEM shots take every logical readout from the program's ``ASSERT_EQ``
values, so a logical error means the decoder disagreed with the assertion.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "jit-basics"))

from lattice_surgery import NOISE_MODELS, compile_case  # noqa: E402
from precompute_replay import checkpoint, file_hash  # noqa: E402
from run import SERIES  # noqa: E402

CASE_FILES = ("circuit.deq", "circuit.deq.jit", "configuration.json")


def thread_plan() -> dict:
    """Return the runtime's default thread placement for this machine."""
    result = subprocess.run(
        [sys.executable, "-m", "deq.runtime", "thread-plan"],
        check=True,
        capture_output=True,
        text=True,
        cwd=HERE,
    )
    return json.loads(result.stdout)


def prepare(
    case: Path,
    *,
    width: int,
    layers: int,
    distance: int,
    probability: float,
    block_seconds: float,
    use_3aux: bool,
    noise: str,
    shots: int,
    seed: int,
) -> dict:
    """Compile ``case`` (if absent) and write ``shots`` fast-DEM samples."""
    import deq_runtime

    if not (case / "configuration.json").exists():
        compile_case(
            case,
            distance=distance,
            probability=probability,
            width=width,
            layers=layers,
            basis="Z",
            seed=seed,
            export_physical=False,
            block_seconds=block_seconds,
            use_3aux=use_3aux,
            noise=noise,
        )
    configuration = json.loads((case / "configuration.json").read_text())
    requested = {
        "width": width,
        "layers": layers,
        "distance": distance,
        "probability": probability,
        "use_3aux": use_3aux,
        "noise": noise,
    }
    mismatched = sorted(key for key, value in requested.items() if configuration.get(key) != value)
    if mismatched:
        raise ValueError(f"{case} was compiled with different {mismatched}")
    samples = []
    for index in range(shots):
        name = f"shot-{index}.b8"
        summary = deq_runtime.sample_jit(
            case / "circuit.deq.jit", case / name, seed=seed + index, shots=1
        )
        if summary["measurements_per_shot"] != configuration["measurements"]:
            raise ValueError("sampled measurement count differs from the case")
        samples.append(
            {
                "file": name,
                "sha256": file_hash(case / name),
                "bytes": summary["bytes_written"],
                "batch_instance": index,
                "seed": seed + index,
                "sampled_errors": summary["errors"],
            }
        )
    manifest = {
        "status": "complete",
        "sampler": "deq_runtime.sample_jit (fast DEM, assertion reference frame)",
        "shots": shots,
        "measurements": configuration["measurements"],
        "samples": samples,
        "input_sha256": {name: file_hash(case / name) for name in CASE_FILES},
    }
    checkpoint(case / "samples.json", manifest)
    return manifest


def run(
    case: Path,
    output: Path,
    *,
    warmup_shots: int,
    measured_shots: int,
    memory_gib: float,
    timeout_seconds: float,
    compiled_worker_threads: int | None,
    compiled_batch_size: int,
    frontend_cpus: str | None,
    diagnostics: bool = False,
    decoder_spin_us: int = 0,
) -> dict:
    from warm_replay import run_point, verify_static_cache

    plan = thread_plan()
    settings = {
        "coordinator": "compiled-window",
        "warmup_shots": warmup_shots,
        "measured_shots": measured_shots,
        "memory_gib": memory_gib,
        "task_timeout_seconds": timeout_seconds,
        "pools": [
            {**pool, "idle_spin_us": decoder_spin_us} for pool in plan["decoder_config"]["pools"]
        ]
        if decoder_spin_us
        else "auto",
        "threads": None,
        "frontend_cpus": frontend_cpus if frontend_cpus is not None else plan["frontend_cpus"],
        "tokio_threads": int(plan["environment"]["TOKIO_WORKER_THREADS"]),
        "compiled_worker_threads": compiled_worker_threads,
        "compiled_batch_size": compiled_batch_size,
        "thread_plan": plan,
        "system_diagnostics": diagnostics,
    }
    cached = output.parent / "Brickwall.deq.bin"
    if cached.exists():
        try:
            verify_static_cache(case / "circuit.deq.jit", cached)
        except ValueError:
            # A rebuilt runtime invalidates the receipt; recompile the library.
            cached.unlink()
            cached.with_name(cached.name + ".metadata.json").unlink(missing_ok=True)
    series = next(item for item in SERIES if item.key == "persistent")
    point = run_point(case, output, series, settings)
    report = {
        "logical_error_shots": point["logical_error_shots"],
        "measured_shots": measured_shots,
    }
    for region, population in point["populations"].items():
        values = sorted(population["latency_ms"])
        report[region] = {
            "samples": population["samples"],
            "mean_us": 1000 * population["mean_ms"],
            "median_us": 1000 * values[len(values) // 2],
            "p99_us": 1000 * values[min(len(values) - 1, math.ceil(0.99 * len(values)) - 1)],
            "max_us": 1000 * values[-1],
        }
    checkpoint(output / "latency.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser("prepare", help="compile a case and draw fast-DEM shots")
    prepare_parser.add_argument("case", type=Path)
    prepare_parser.add_argument("--width", type=int, default=128)
    prepare_parser.add_argument("--layers", type=int, default=1000)
    prepare_parser.add_argument("--distance", type=int, default=7)
    prepare_parser.add_argument("--probability", type=float, default=1e-5)
    prepare_parser.add_argument(
        "--block-seconds", type=float, default=0.007, help="duration of d syndrome rounds"
    )
    prepare_parser.add_argument("--circuit-level", dest="use_3aux", action="store_false",
                                help="CNOT extraction instead of pairwise-measurement 3aux")
    prepare_parser.add_argument("--noise", choices=NOISE_MODELS, default="measurement")
    prepare_parser.add_argument("--shots", type=int, default=4)
    prepare_parser.add_argument("--seed", type=int, default=2026)
    run_parser = commands.add_parser("run", help="replay a prepared case")
    run_parser.add_argument("case", type=Path)
    run_parser.add_argument("output", type=Path, help="fresh run directory")
    run_parser.add_argument("--warmup-shots", type=int, default=2)
    run_parser.add_argument("--measured-shots", type=int, default=10)
    run_parser.add_argument("--memory-gib", type=float, default=64)
    run_parser.add_argument("--timeout-seconds", type=float, default=6 * 3600)
    run_parser.add_argument("--compiled-worker-threads", type=int)
    run_parser.add_argument("--compiled-batch-size", type=int, default=8)
    run_parser.add_argument("--frontend-cpus", help="taskset CPU list; defaults to the thread plan")
    run_parser.add_argument(
        "--decoder-spin-us", type=int, default=0,
        help="microseconds idle decoder workers poll before sleeping",
    )
    run_parser.add_argument(
        "--diagnostics", action="store_true", help="also trace input delivery (adds observer cost)"
    )
    arguments = parser.parse_args()
    if arguments.command == "prepare":
        manifest = prepare(
            arguments.case,
            width=arguments.width,
            layers=arguments.layers,
            distance=arguments.distance,
            probability=arguments.probability,
            block_seconds=arguments.block_seconds,
            use_3aux=arguments.use_3aux,
            noise=arguments.noise,
            shots=arguments.shots,
            seed=arguments.seed,
        )
        print(json.dumps({key: value for key, value in manifest.items() if key != "samples"}))
    else:
        report = run(
            arguments.case,
            arguments.output,
            warmup_shots=arguments.warmup_shots,
            measured_shots=arguments.measured_shots,
            memory_gib=arguments.memory_gib,
            timeout_seconds=arguments.timeout_seconds,
            compiled_worker_threads=arguments.compiled_worker_threads,
            compiled_batch_size=arguments.compiled_batch_size,
            frontend_cpus=arguments.frontend_cpus,
            diagnostics=arguments.diagnostics,
            decoder_spin_us=arguments.decoder_spin_us,
        )
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
