"""Evaluate whole-program LER with `deq simulate ler` for each decoder, sampler and coordinator."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "jit-basics"))

from lattice_surgery import circuit_source
from study_utils import run_process, save_json

DECODERS = {"mwpm": "MWPM", "mwpf": "MWPF c=10"}
# Stim simulates the circuit; fast-DEM samples the program's error model and
# takes its noiseless reference from the assertions (``--fast-dem``).
SAMPLERS = {"stim": "Stim", "fast-dem": "fast-DEM"}
# The window coordinator decodes with both samplers; the block coordinator,
# which needs a static program, checks its decoding with fast-DEM samples.
CURVES = [
    *((decoder, sampler, "window") for decoder in DECODERS for sampler in SAMPLERS),
    *((decoder, "fast-dem", "block") for decoder in DECODERS),
]
WORKLOAD = dict(distance=7, probability=0.001, layers=50, basis="Z", seed=42, circuit="ladder")
TARGET_ERRORS = 50
STOP_RATE = 0.8
MAX_WIDTH = 32
MAX_SHOTS = 10_000_000


def parallelism(width: int, cpus: int) -> tuple[int, int, int]:
    """Return parallel jobs, decoder threads per job, and shots per batch at ``width``.

    Each batch simulates its shots one after another, so several batches run in
    parallel, each still decoding a shot's windows concurrently. Wide programs
    need few shots per error, but each batch also pays a startup cost that grows
    with width, so batches keep at least eight shots.
    """
    jobs = max(1, cpus // 3)
    return jobs, max(1, cpus // jobs), max(8, 100 // width)


def parse_result(log: str) -> dict:
    _, marker, summary = log.rpartition("=== Simulation Results ===")
    if not marker:
        raise ValueError("CLI did not report completed simulation results")
    counts = {}
    for key, label in (
        ("shots", "Shots"),
        ("errors", "Logical errors"),
        ("failed", "Failed shots"),
    ):
        match = re.search(rf"^\s*{label}:\s+(\d+)\s*$", summary, re.MULTILINE)
        if match is None:
            raise ValueError(f"CLI result is missing {label}")
        counts[key] = int(match[1])
    if counts["failed"] or not 0 < counts["errors"] <= counts["shots"]:
        raise ValueError(f"failed or invalid simulation counts: {counts}")
    if counts["errors"] < TARGET_ERRORS:
        raise ValueError(f"error target was not reached: {counts}")
    return {**counts, "rate": counts["errors"] / counts["shots"]}


def identity() -> dict:
    native = importlib.import_module("deq_runtime.deq_runtime").__file__
    parser = importlib.import_module("deqagram.deqagram").__file__
    if native is None or parser is None:
        raise RuntimeError("cannot identify the native runtime and parser")
    deq = HERE.parents[3]
    paths = [
        Path(native),
        Path(parser),
        Path(__file__),
        HERE / "study_utils.py",
        HERE.parent / "jit-basics/lattice_surgery.py",
        deq / "deq/cli/jit.py",
        deq / "deq/cli/simulate.py",
        deq / "deq/transpiler/program_timing.py",
        deq / "deq/transpiler/program_artifacts.py",
    ]
    return {
        "python": sys.version,
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("deq", "deq-runtime", "stim")
        },
        "sha256": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths
        },
    }


def evaluate(
    output: Path, *, cpus: int, memory_gib: float, resume: bool
) -> dict:
    if cpus < 1:
        raise ValueError("cpus must be positive")
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    settings = {
        **WORKLOAD,
        "cpus": cpus,
        "memory_gib": memory_gib,
        "target_errors": TARGET_ERRORS,
        "stop_rate": STOP_RATE,
        "max_width": MAX_WIDTH,
        "max_shots": MAX_SHOTS,
        "buffer_radius": 1,
        "lookahead_radius": 0,
        "persistent_decoder": True,
    }
    provenance = identity()
    if output.exists():
        if not resume:
            raise FileExistsError(f"use --resume or a new results path: {output}")
        result = json.loads(output.read_text())
        if result["settings"] != settings or result["provenance"] != provenance:
            raise ValueError("resume requires identical code, binaries and settings")
    else:
        result = {
            "input_protocol": "fresh Stim and fast-DEM samples; window and block coordinators",
            "settings": settings,
            "provenance": provenance,
            "points": [],
            "status": "running",
        }
    save_json(output, result)
    width = 1
    try:
        while width <= MAX_WIDTH:
            stopped = {curve(point) for point in result["points"] if point["rate"] > STOP_RATE}
            if stopped == set(CURVES):
                break
            case = output.parent / "ler-work" / f"w{width}"
            case.mkdir(parents=True, exist_ok=True)
            source = circuit_source(width=width, **WORKLOAD)
            source_path = case / "circuit.deq"
            if source_path.exists() and source_path.read_text() != source:
                raise ValueError(f"workload changed: {source_path}")
            source_path.write_text(source)
            for decoder, sampler, coordinator in CURVES:
                if (decoder, sampler, coordinator) in stopped or any(
                    p["width"] == width and curve(p) == (decoder, sampler, coordinator)
                    for p in result["points"]
                ):
                    continue
                block = coordinator == "block"
                run = case / (f"{decoder}-{sampler}" + ("-block" if block else ""))
                run.mkdir()  # A failed attempt must be inspected, not silently overwritten.
                jobs, threads, batch = parallelism(width, cpus)
                decoder_config = {"parallel": threads}
                if decoder == "mwpf":
                    decoder_config["cluster_node_limit"] = 10
                command = [
                    sys.executable,
                    "-m",
                    "deq",
                    "simulate",
                    "ler",
                    str(source_path),
                    "--program",
                    "Ladder",
                    "--errors",
                    str(TARGET_ERRORS),
                    "--shots",
                    str(MAX_SHOTS),
                    "--batch-size",
                    str(batch),
                    "--jobs",
                    str(jobs),
                    "--decoder",
                    decoder,
                    "--decoder-config",
                    json.dumps(decoder_config),
                    "--coordinator",
                    coordinator,
                    "--coordinator-config",
                    json.dumps(
                        # Parallel jobs share the CPUs, so block workers neither pin nor poll.
                        {"worker_threads": 1, "cpus": "inherit", "idle_spin_us": 0}
                        if block
                        else {
                            "buffer_radius": 1,
                            "lookahead_radius": 0,
                            "persistent_decoder": True,
                            "assert_parity_factor": True,
                        }
                    ),
                    "--simulator",
                    "static" if block else "jit-static",
                    "--loss-model",
                    "none",
                    "--seed",
                    str(WORKLOAD["seed"]),
                    "--save",
                    str(run),
                    "--timeout",
                    "36000",
                    "--skip-mako-warning",
                ]
                if sampler == "fast-dem":
                    command.append("--fast-dem")
                else:
                    command.extend(["--sampler", "stim"])
                save_json(run / "command.json", command)
                print(
                    f"W={width} {label(decoder, sampler, coordinator)}: "
                    f"collecting at least {TARGET_ERRORS} errors",
                    flush=True,
                )
                resources = run_process(
                    command,
                    run / "cli.log",
                    memory_gib=memory_gib,
                    timeout_seconds=36_000,
                    cwd=HERE.parents[3],
                )
                point = {
                    "width": width,
                    "decoder": decoder,
                    "sampler": sampler,
                    "coordinator": coordinator,
                    "jobs": jobs,
                    "threads_per_job": threads,
                    "batch_size": batch,
                    **parse_result((run / "cli.log").read_text()),
                    **resources,
                    "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
                }
                result["points"].append(point)
                result["status"] = "running"
                result.pop("failure", None)
                save_json(output, result)
                print(
                    f"  {point['errors']}/{point['shots']} = {point['rate']:.4%}",
                    flush=True,
                )
            width *= 2
        result["status"] = "complete"
        result.pop("failure", None)
        save_json(output, result)
    except (Exception, KeyboardInterrupt) as error:
        result.update(status="failed", failure={"width": width, "message": str(error)})
        save_json(output, result)
        raise
    return result


def curve(point: dict) -> tuple[str, str, str]:
    return point["decoder"], point["sampler"], point["coordinator"]


def label(decoder: str, sampler: str, coordinator: str) -> str:
    block = ", block coordinator" if coordinator == "block" else ""
    return f"{DECODERS[decoder]}{block}, {SAMPLERS[sampler]} samples"


def wilson(errors: int, shots: int) -> tuple[float, float]:
    rate = errors / shots
    z = 1.959963984540054
    scale = 1 + z * z / shots
    center = (rate + z * z / (2 * shots)) / scale
    half = z * math.sqrt(rate * (1 - rate) / shots + z * z / (4 * shots**2)) / scale
    return center - half, center + half


def plot(document: dict, output: Path, *, allow_incomplete: bool = False) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if document["status"] not in {"complete", "failed", "stopped"}:
        raise ValueError("evaluation must finish or stop before publication")
    if document["status"] != "complete" and not allow_incomplete:
        raise ValueError("only completed evaluations can be published")
    colors = {"mwpm": "#e67e00", "mwpf": "#8b45b4"}
    # Marker, line, and a horizontal nudge so that curves sharing samples stay visible.
    styles = {
        ("stim", "window"): ("o", "-", 0.95),
        ("fast-dem", "window"): ("s", "--", 1.0),
        ("fast-dem", "block"): ("^", ":", 1.05),
    }
    curves = []
    for decoder, sampler, coordinator in CURVES:
        points = sorted(
            (p for p in document["points"] if curve(p) == (decoder, sampler, coordinator)),
            key=lambda p: p["width"],
        )
        if [p["width"] for p in points] != [
            2**index for index in range(len(points))
        ] or not points:
            raise ValueError("each curve must contain consecutive powers of two")
        for index, point in enumerate(points):
            if (
                point["failed"]
                or point["errors"] < TARGET_ERRORS
                or not 0 < point["errors"] <= point["shots"]
                or point["rate"] != point["errors"] / point["shots"]
            ):
                raise ValueError("invalid or insufficiently sampled LER point")
            if point["rate"] > STOP_RATE and index != len(points) - 1:
                raise ValueError("each curve must end at its first rate above 80%")
        incomplete = points[-1]["rate"] <= STOP_RATE and points[-1]["width"] < MAX_WIDTH
        if incomplete and (not allow_incomplete or document["status"] == "complete"):
            raise ValueError(f"each completed curve must end above 80% or at W={MAX_WIDTH}")
        curves.append((decoder, sampler, coordinator, points, incomplete))
    figure, axis = plt.subplots(figsize=(8, 4.5))
    for decoder, sampler, coordinator, points, incomplete in curves:
        marker, line, nudge = styles[sampler, coordinator]
        bounds = [wilson(p["errors"], p["shots"]) for p in points]
        axis.errorbar(
            [p["width"] * nudge for p in points],
            [p["rate"] for p in points],
            yerr=[
                [max(0, p["rate"] - bound[0]) for p, bound in zip(points, bounds)],
                [max(0, bound[1] - p["rate"]) for p, bound in zip(points, bounds)],
            ],
            marker=marker,
            markerfacecolor="none" if coordinator == "block" else colors[decoder],
            linestyle=line,
            color=colors[decoder],
            label=label(decoder, sampler, coordinator) + (" (incomplete)" if incomplete else ""),
            capsize=3,
        )
    widths = sorted({point["width"] for point in document["points"]})
    axis.set_xscale("log", base=2)
    axis.set_yscale("log")
    axis.set_xticks(widths, widths)
    axis.set_ylim(top=1.1)
    axis.set_xlabel("Data patches W")
    axis.set_ylabel("Whole-program logical error rate")
    axis.axhline(
        STOP_RATE,
        color="gray",
        linestyle="--",
        linewidth=1,
        label="80% stopping threshold",
    )
    axis.grid(alpha=0.2)
    axis.legend(frameon=False, loc="lower right", fontsize=9)
    if any(incomplete for *_, incomplete in curves):
        figure.text(
            0.5,
            0.01,
            f"Incomplete curves end at measured points, not at an 80% crossing or W={MAX_WIDTH}.",
            ha="center",
            fontsize=9,
        )
        figure.tight_layout(rect=(0, 0.04, 1, 1))
    else:
        figure.tight_layout()
    figure.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "ler-results.json")
    parser.add_argument("--cpus", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--memory-gib", type=float, default=24)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="Publish stopped results with incomplete curves explicitly labeled; requires --plot-only",
    )
    args = parser.parse_args()
    if args.allow_incomplete and not args.plot_only:
        parser.error("--allow-incomplete requires --plot-only")
    document = (
        json.loads(args.results.read_text())
        if args.plot_only
        else evaluate(
            args.results,
            cpus=args.cpus,
            memory_gib=args.memory_gib,
            resume=args.resume,
        )
    )
    plot(
        document,
        args.results.with_name("logical-error-rate.png"),
        allow_incomplete=args.allow_incomplete,
    )


if __name__ == "__main__":
    main()
