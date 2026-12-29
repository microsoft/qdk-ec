"""Block-coordinator latency against width with 100 us syndrome-extraction rounds.

The block-coordinator sweep of ``../run-block-coordinator/run.py``, with
PyMatching in place of MWPM next to MWPF c=10 (widths 2, 4, ... 1024), on the
circuit of ``../run-block-latency-timeline/run.py``: the GigaQuop ladder (d=7,
pairwise 3aux extraction, measurement flips as the only noise) with 100 us
rounds, so 0.7 ms blocks, and no classical feedforward. The W=128 points therefore decode
the same circuit as the timeline's one-billion-CNOT shots, only 78.7 times
shorter: 100,000 ladder layers (200,002 blocks, 140 s) per shot. A
configuration that cannot keep up falls ever further behind within a shot, so
its latency jumps above the width where it stops keeping up.

The ladder's CNOTs apply no classical feedforward (``--no-feedforward``).
Their corrections are Paulis, which a client can track as a Pauli frame and
apply to the readouts in post-processing; fed forward, they would make each XX
readout of a layer wait for the next one along the ladder. This works only
because the corrections are Pauli: a non-Pauli correction must be applied in
the middle of the circuit. Without feedforward, each layer's merges are also
emitted with even controls before odd ones, so that no decoding window waits
for a chain of windows along the ladder either. The samples have a fixed
gauge (``--fixed-gauge``), so the frame is trivial and the asserted final
values are physical (see ``../README.md``, "Real-time decoding with the block
coordinator").

The error rates are 1e-3, 1e-4 and 1e-5, each with both decoders. A series
stops after its first width with a mean latency above one second; a run whose
first measured shot is already over one second ends there, and that shot
stands for the width. Each width decodes five shots after one discarded warm-up shot: only the
intermediate readouts matter here, over a million of them per shot at W=2, so
the final readouts, a few per shot, are not shown. W=1 has no intermediate
readouts and is skipped.

Each width's program is built with ``../generate_large_jit.py``. Its shots are
sampled into an uncompressed file before decoding, so that neither sampling
nor decompression limits the replay; a width whose six shots do not fit on the
disk (W=1024, about 1.3 TB) gets as many as fit, and at least two. The static
simulator replays them against a block-coordinator server in real time, as in
the timeline. Latency is measured from the scheduled completion of the latest
gadget a readout depended on to its arrival at the client. The first few tens
of milliseconds of every shot deliver inputs late while the server starts the
shot; they are a small tail of each 140 s shot.

The server's placement and host preparation are the timeline's, so the two
measure the same configuration: block coordinator on CPUs 0-7 (six workers,
owner, planner), replay threads on 8-10, other server threads on 11-23 (kept
awake), the decoder pool on 24-38, jemalloc with background purging, and CPU 47
for everything else on the host (see ``../run-block-latency-timeline/run.py``).
CPUs 39-46 hold the timeline's sampler and stay idle here; giving them to the
pool did not change the latency. The configurations differ only once a run
falls behind: here the coordinator holds up to 2^22 live gadgets, so that a run
falling behind reports its latency instead of failing. A width falls behind
when the coordinator's owner thread, which dispatches every decoder call,
cannot keep up; adding workers or pool threads does not help.
Every result and raw run stays in this folder, one ``p*/`` directory per error
rate (git-ignored); only ``performance.png`` is tracked. Rerunning resumes
after the last finished run.

Usage, from the repository root::

    python deq/documents/tutorial/examples/decoder-performance/run-block-100us/run.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import psutil

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
sys.path.insert(0, str(PARENT))


def load(name: str, path: Path):
    specification = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(specification)
    sys.modules[name] = module
    specification.loader.exec_module(module)
    return module


timeline = load("block_latency_timeline_run", PARENT / "run-block-latency-timeline" / "run.py")
figure = load("block_100us_plot", HERE / "plot.py")

PROBABILITIES = (1e-3, 1e-4, 1e-5)
SERIES = {
    "block_pymatching": {"label": "Block PyMatching", "decoder": "pymatching", "config": {}},
    "block_mwpf": {"label": "Block MWPF c=10", "decoder": "mwpf", "config": {"cluster_node_limit": 10}},
}
LAYERS = 100_000
FIRST_WIDTH = 2
MAX_WIDTH = 1024
SHOTS = 5
BLOCK_SECONDS = 0.0007
REGISTRATION_LEAD_SECONDS = 2 * BLOCK_SECONDS
WARMUP_SHOTS = 1
STOP_MEAN_MS = 1_000
SAMPLE_SEED = 1
SAMPLER_THREADS = 44
POOL_CPUS = timeline.POOL_CPUS
COORDINATOR_WORKERS = 6
COORDINATOR_CPUS = timeline.COORDINATOR_CPUS
SERVER_CPUS = timeline.SERVER_CPUS
# Live gadgets the block coordinator holds. Its default, 2^16, ends a shot
# that falls about three seconds behind at W=8 with an error rather than the
# latency this sweep measures.
COORDINATOR_SLOTS = 1 << 22
MEMORY_FRACTION = 0.85
POLL_SECONDS = 2
QUANTILES = 1_000
LARGE_FILES = ("circuit.deq.jit.gz", "circuit.deq.bin.gz", "samples.b8")
# Disk kept free beside the samples, for the next width's program and the results.
DISK_MARGIN_BYTES = 40 << 30


def log(message: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def directory(probability: float) -> Path:
    return HERE / f"p{probability:.0e}"


def program_seconds(layers: int) -> float:
    return (2 * layers + 2) * BLOCK_SECONDS


def generate(case: Path, width: int, probability: float, layers: int) -> dict:
    program = case / "program"
    summary_file = program / "program.json"
    if summary_file.exists() and all((program / name).exists() for name in LARGE_FILES[:2]):
        return json.loads(summary_file.read_text())
    program.mkdir(parents=True, exist_ok=True)
    with (case / "generate.log").open("w") as output:
        subprocess.run(
            [
                sys.executable, str(PARENT / "generate_large_jit.py"),
                "--directory", str(program),
                "--width", str(width),
                "--layers", str(layers),
                "--block-seconds", str(BLOCK_SECONDS),
                "--use-3aux", "--noise", "measurement", "--no-feedforward",
                "--probability", str(probability),
                "--static",
            ],
            check=True, stdout=output, stderr=subprocess.STDOUT,
        )
    return json.loads(summary_file.read_text())


def sample(case: Path, shots: int) -> Path:
    samples = case / "program" / "samples.b8"
    if samples.exists():
        return samples
    partial = samples.with_suffix(".partial")
    with (case / "sample.log").open("w") as output:
        subprocess.run(
            [
                sys.executable, "-m", "deq.runtime", "sample-jit",
                str(case / "program" / "circuit.deq.jit.gz"), str(partial),
                "--shots", str(shots), "--seed", str(SAMPLE_SEED), "--threads", str(SAMPLER_THREADS),
                "--fixed-gauge",
            ],
            check=True, stdout=output, stderr=subprocess.STDOUT,
            env={**os.environ, **timeline.ENVIRONMENT},
        )
    partial.replace(samples)
    return samples


def overloaded_shot(log_file: Path) -> dict | None:
    """The first measured shot in the server log, if its mean latency is over the stop threshold."""
    for line in log_file.read_text(errors="replace").splitlines():
        if line.startswith("{") and '"shot"' in line and '"warmup":false' in line:
            shot = json.loads(line)
            if shot["from_latest_input"]["mean_us"] > 1000 * STOP_MEAN_MS:
                return shot
            return None
    return None


def measure(run: Path, program: Path, samples: Path, series: str, shots: int, gadgets: int, layers: int) -> dict | None:
    """Replay ``shots`` shots against a server; the summary, or ``None`` if the run was stopped.

    A run whose first measured shot is already over the stop threshold ends
    there, and its summary is that shot's.
    """
    run.mkdir(parents=True, exist_ok=True)
    configuration = SERIES[series]
    simulator = {
        "samples_filepath": str(samples),
        "shots": shots,
        "warmup_shots": WARMUP_SHOTS,
        "strict_timing": True,
        "registration_lead_seconds": REGISTRATION_LEAD_SECONDS,
        "cpus": timeline.SIMULATOR_CPUS,
        "output": str(run / "summary.json.partial"),
        "schedule_window": max(1 << 20, 1 << math.ceil(math.log2(gadgets))),
    }
    server = [
        sys.executable, "-m", "deq.runtime", "server",
        "--addr", "[::1]:0",
        "--decoder", configuration["decoder"],
        "--decoder-config", json.dumps({
            **configuration["config"],
            "pools": [{"name": "node-1", "cpus": POOL_CPUS, "max_initializations": 2, "idle_spin_us": 1_000_000}],
        }),
        "--coordinator", "block",
        "--coordinator-config", json.dumps(
            {"worker_threads": COORDINATOR_WORKERS, "cpus": COORDINATOR_CPUS, "slots": COORDINATOR_SLOTS}
        ),
        "--controller", "static",
        "--controller-config", json.dumps({"filepath": str(program / "circuit.deq.bin.gz"), "stream_program": True}),
        "--simulator", "static",
        "--simulator-config", json.dumps(simulator),
    ]
    (run / "commands.json").write_text(json.dumps({"server": server, "environment": timeline.ENVIRONMENT}, indent=2) + "\n")
    limit = MEMORY_FRACTION * psutil.virtual_memory().total
    deadline = max(3600, 4 * shots * (program_seconds(layers) + STOP_MEAN_MS / 1000))
    stopped = None
    early = None
    started = time.monotonic()
    with timeline.keep_awake(SERVER_CPUS), (run / "server.log").open("w") as server_log, (
        run / "rss.jsonl"
    ).open("w") as rss_log:
        decoding = subprocess.Popen(
            server, stdout=server_log, stderr=subprocess.STDOUT, env={**os.environ, **timeline.ENVIRONMENT}, cwd=run,
            preexec_fn=lambda: os.sched_setaffinity(0, set(SERVER_CPUS)),
        )
        try:
            while decoding.poll() is None:
                time.sleep(POLL_SECONDS)
                seconds = time.monotonic() - started
                try:
                    usage = timeline.memory(decoding.pid)
                except (FileNotFoundError, KeyError):
                    continue
                rss_log.write(json.dumps({"seconds": seconds, **usage}) + "\n")
                rss_log.flush()
                if usage["rss_bytes"] > limit:
                    stopped = {"reason": f"server memory exceeded {limit / 2**30:.0f} GiB", "seconds": seconds, **usage}
                elif seconds > deadline:
                    stopped = {"reason": f"not finished after {deadline:.0f} s", "seconds": seconds, **usage}
                if stopped:
                    break
                server_log.flush()
                early = overloaded_shot(run / "server.log")
                if early:
                    break
            if stopped is None and early is None and decoding.returncode:
                server_log.flush()
                stopped = {"reason": timeline.server_error(run / "server.log"), "seconds": time.monotonic() - started}
        finally:
            timeline.stop([decoding])
    if stopped is not None:
        (run / "stopped.json").write_text(json.dumps(stopped, indent=2) + "\n")
        return None
    if early is not None:
        summary = {
            "from_latest_input": early["from_latest_input"],
            "final": early["final"],
            "logical_error_shots": int(early["logical_error"]),
            "peak_rss_gib": early["peak_rss_gib"],
            "wall_seconds": time.monotonic() - started,
            "shots": 1,
            "stopped_after_first_shot": True,
        }
        (run / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
        return summary
    (run / "summary.json.partial").replace(run / "summary.json")
    return json.loads((run / "summary.json").read_text())


def population(histogram: dict) -> dict:
    """The parent sweep's population summary, from a replay log-histogram in nanoseconds."""
    if not histogram["samples"]:
        return {"samples": 0, "mean_ms": None, "median_ms": None, "quantiles_ms": []}
    return {
        "samples": histogram["samples"],
        "mean_ms": histogram["mean_us"] / 1000,
        "median_ms": histogram["median_us"] / 1000,
        "p99_ms": histogram["p99_us"] / 1000,
        "max_ms": histogram["max_us"] / 1000,
        "quantiles_ms": figure.quantiles_ms(histogram["buckets"], QUANTILES),
    }


def point(series: str, width: int, shots: int, summary: dict | None, run: Path) -> dict:
    result = {"series": series, "width": width, "shots": shots - WARMUP_SHOTS, "warmup_shots": WARMUP_SHOTS}
    if summary is None:
        return {**result, "stopped": json.loads((run / "stopped.json").read_text())}
    if summary.get("stopped_after_first_shot"):
        result["shots"] = 1
    return {
        **result,
        "populations": {
            "intermediate": population(summary["from_latest_input"]),
            "final": population(summary["final"]),
        },
        "logical_error_shots": summary["logical_error_shots"],
        "peak_rss_gib": summary["peak_rss_gib"],
        "wall_seconds": summary["wall_seconds"],
    }


def overloaded(result: dict) -> bool:
    return "stopped" in result or result["populations"]["intermediate"]["mean_ms"] > STOP_MEAN_MS


def planned_shots(case: Path, program: dict) -> int:
    """Shots to sample at this width: ``SHOTS`` after the warm-up, or as many as the disk holds."""
    shot_bytes = -(-program["measurements"] // 8)
    fitting = (shutil.disk_usage(case).free - DISK_MARGIN_BYTES) // shot_bytes
    shots = min(SHOTS + WARMUP_SHOTS, fitting)
    if shots < WARMUP_SHOTS + 1:
        raise RuntimeError(f"{case}: the disk holds no measured shot of {shot_bytes / 1e9:.0f} GB")
    return shots


def evaluate(probability: float, layers: int, max_width: int, keep_files: bool) -> None:
    root = directory(probability)
    root.mkdir(parents=True, exist_ok=True)
    results_file = root / "results.json"
    document = (
        json.loads(results_file.read_text())
        if results_file.exists()
        else {
            "probability": probability,
            "layers": layers,
            "block_seconds": BLOCK_SECONDS,
            "program_seconds": program_seconds(layers),
            "series": [{"key": key, "label": value["label"]} for key, value in SERIES.items()],
            "points": [],
        }
    )
    if document["layers"] != layers:
        raise ValueError(f"{results_file} has {document['layers']} layers; use the same --layers or a fresh directory")
    done = {(item["series"], item["width"]): item for item in document["points"]}
    active = [
        series["key"]
        for series in document["series"]
        if not any(overloaded(item) for item in document["points"] if item["series"] == series["key"])
    ]
    width = FIRST_WIDTH
    while width <= max_width and active:
        pending = [key for key in active if (key, width) not in done]
        if pending:
            case = root / f"w{width}"
            log(f"p={probability:g} W={width}: generating {layers} layers")
            program = generate(case, width, probability, layers)
            samples = case / "program" / "samples.b8"
            shots = (
                samples.stat().st_size // -(-program["measurements"] // 8)
                if samples.exists()
                else planned_shots(case, program)
            )
            log(f"p={probability:g} W={width}: sampling {shots} shots")
            samples = sample(case, shots)
            log(
                f"p={probability:g} W={width}: {program['cnots']} CNOTs per shot, "
                f"{samples.stat().st_size / 1e9:.2f} GB of samples; {shutil.disk_usage(case).free / 1e9:.0f} GB free"
            )
            try:
                for key in pending:
                    run = case / key
                    summary = measure(run, case / "program", samples, key, shots, program["gadgets"], layers)
                    result = point(key, width, shots, summary, run)
                    document["points"].append(result)
                    done[(key, width)] = result
                    results_file.write_text(json.dumps(document, indent=1) + "\n")
                    if "stopped" in result:
                        log(f"p={probability:g} W={width} {key}: stopped, {result['stopped']['reason']}")
                    else:
                        means = ", ".join(
                            f"{region} {group['mean_ms']:.3f} ms"
                            for region, group in result["populations"].items()
                            if group["samples"]
                        )
                        log(f"p={probability:g} W={width} {key}: mean {means}")
            finally:
                if not keep_files:
                    for name in LARGE_FILES:
                        (case / "program" / name).unlink(missing_ok=True)
        active = [key for key in active if not overloaded(done[(key, width)])]
        width *= 2
    document["status"] = "complete"
    results_file.write_text(json.dumps(document, indent=1) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--probabilities", type=float, nargs="+", default=list(PROBABILITIES))
    parser.add_argument("--layers", type=int, default=LAYERS, help=f"ladder layers per shot (default: {LAYERS})")
    parser.add_argument("--max-width", type=int, default=MAX_WIDTH)
    parser.add_argument("--keep-files", action="store_true", help="keep each width's programs and samples")
    parser.add_argument("--plot-only", action="store_true", help="redraw the figure from saved results")
    parser.add_argument("--output", type=Path, default=HERE / "performance.png")
    arguments = parser.parse_args()
    if not arguments.plot_only:
        if not timeline.JEMALLOC.exists():
            parser.error(f"{timeline.JEMALLOC} is missing; install it with: apt install libjemalloc2")
        timeline.check_isolation()
        for probability in arguments.probabilities:
            evaluate(probability, arguments.layers, arguments.max_width, arguments.keep_files)
    documents = {
        probability: json.loads((directory(probability) / "results.json").read_text())
        for probability in arguments.probabilities
    }
    figure.draw(documents, arguments.output)
    log(f"figure {arguments.output}")


if __name__ == "__main__":
    main()
