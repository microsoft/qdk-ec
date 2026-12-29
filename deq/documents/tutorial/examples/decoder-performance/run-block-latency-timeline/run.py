"""Readout latency and memory over time while decoding GigaQuop CNOT ladders in real time.

For each case (width W, physical error rate p), this script

1. generates a ladder with ``../generate_large_jit.py`` (the README's GigaQuop
   circuit: d=7, pairwise 3aux extraction, measurement-flip noise) with 100 us
   syndrome-extraction rounds, so 0.7 ms blocks, after checking that the disk
   can hold it. Every case has the same 7,874,016 layers: one billion CNOTs at
   W=128 and about 244 million at W=32. The CNOTs apply no classical
   feedforward (``--no-feedforward``): their corrections are Paulis, which a
   client can apply in post-processing instead, so no readout waits for
   another, and each layer's merges are emitted with even controls first, so
   no decoding window waits for a chain along the ladder (see ``../README.md``,
   "Real-time decoding with the block coordinator");
2. decodes one shot in real time with PyMatching (``--decoder``; MWPM is the
   other choice) on the block coordinator, streaming
   the compact static program from disk and fast-DEM samples through a FIFO,
   so that no sample file is stored. The samples have a fixed gauge
   (``--fixed-gauge``), whose trivial Pauli frame keeps the asserted final
   values physical without feedforward;
3. records the ``from_latest_input`` latency of every 1/100 of the program's
   readouts (1/1000 for W=128 at p=1e-4, which MWPM cannot keep up with) as
   one log-histogram JSON line, and the server's resident and peak memory every
   10 s;
4. deletes the large program files and draws the case's figure with ``plot.py``.

A case that does not keep up falls further behind as the shot goes on, and
the measurements waiting to be decoded take ever more memory. Such a shot is
stopped once the server's memory exceeds 85% of the host's (or when the server
stops on its own), and the figure shows it up to that point. W=128 at p=1e-4
keeps up with PyMatching (a 302 us mean) but not with MWPM, whose shots
reached about 130 GB and were stopped after about 42 minutes. For that case the
replay keeps the completion times of 2^28 recent gadgets (2 GiB), so that its
window does not end a shot falling behind first; at the default 2^20 (8 MB),
used by the other cases, a shot falling behind by a third of real time stopped
after about 8 s.

The server process also runs the replay, which keeps no per-readout state: it
stores each completed chunk of decoded readouts in an unlinked temporary file
and reads back only the readouts the program's assertions use, so the memory
the figures show does not grow with the shot's length.

Cases run in order: W=32 then W=128 at p=1e-5, then both at p=1e-4. A case
with a ``summary.json`` or ``stopped.json`` is skipped, so rerunning the
script resumes after the last finished case; an interrupted shot restarts.
Each shot takes about 3.1 hours of program time.

The placement is tuned for the 48-CPU, two-node Xeon 6973P-C VM (see
``../README.md``, "Tuning the host", and ``../run-block-coordinator/run.py``):
block coordinator on CPUs 0-7 (six workers, owner, planner), simulator replay
threads on 8-10, other server threads on 11-23 (kept awake by ``SCHED_IDLE``
busy loops), the decoder pool on 24-38, the sampler's eight threads on 39-46,
which keep about 1.6 times ahead of real time at W=128, jemalloc preloaded with
background purging (``../README.md`` keeps freed memory instead; at W=128 and
p=1e-5 the two give the same latency, but kept memory only ever grows), and
CPU 47 for everything else on the host.

Everything else must stay off the measured CPUs: the Azure VM agent, its
extensions, Defender, Azure Monitor, cron jobs, the daily ``clamscan``, an
editor's remote server, and the kernel's unbound work. Pinning the agents
alone was not enough: they restart on their own, and an unpinned editor
process preempting a decoder pool worker raised the p99 at W=32 and p=1e-4
from 1.4 ms to 8 ms until it was confined. Before measuring, move the
launching shell into a cgroup of its own, then confine the rest of the host to
CPU 47 (until the next reboot)::

    sudo mkdir -p /sys/fs/cgroup/deqbench
    echo 0-47 | sudo tee /sys/fs/cgroup/deqbench/cpuset.cpus
    echo 0-1 | sudo tee /sys/fs/cgroup/deqbench/cpuset.mems
    echo $$ | sudo tee /sys/fs/cgroup/deqbench/cgroup.procs
    for unit in user.slice system.slice init.scope azure.slice; do
        sudo systemctl set-property --runtime "$unit" AllowedCPUs=47
    done
    echo 47 | sudo tee /sys/fs/cgroup/mde/cpuset.cpus
    echo 8000,00000000 | sudo tee /sys/devices/virtual/workqueue/cpumask
    sudo sysctl -w kernel.numa_balancing=0

Automatic NUMA balancing samples the server's pages by unmapping them, and
migrated about 56 GB of them over a day of runs; with it off, the mean at W=128
and p=1e-5 fell from 808 to 785 us.

The Defender extension resets the ``/mde`` cpuset when it restarts its daemon,
so reapply these settings every few seconds during a run, from CPU 47. The
script warns when a group outside its own can use another CPU. A reboot undoes
all of this, and on this VM it also reimages the root disk, removing jemalloc
and the compilers; reinstall them before resuming.

Usage, from the repository root::

    python deq/documents/tutorial/examples/decoder-performance/run-block-latency-timeline/run.py
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from contextlib import contextmanager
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
sys.path.insert(0, str(HERE))

import plot

CASES = ((32, 1e-5), (128, 1e-5), (32, 1e-4), (128, 1e-4))
# One billion CNOTs at W=128, whose layers hold 127 CNOTs each.
LAYERS = 7_874_016
BINS = 100
# With MWPM, this case falls behind and is stopped early, so it gets finer bins.
CASE_BINS = {(128, 1e-4): 1000}
BLOCK_SECONDS = 0.0007
# Recent gadgets whose completion times the replay keeps: how far a shot can
# fall behind. Each costs 8 bytes of the server's memory, filled at its start.
SCHEDULE_WINDOW = 1 << 20
CASE_SCHEDULE_WINDOW = {(128, 1e-4): 1 << 28}
MEMORY_FRACTION = 0.85
POLL_SECONDS = 10
REGISTRATION_LEAD_SECONDS = 2 * BLOCK_SECONDS
SAMPLE_SEED = 1
DECODER = "pymatching"
# The compressed JIT and static libraries take about 30 and 83 B per CNOT; keep a margin.
BYTES_PER_CNOT = 200
COORDINATOR_CPUS = "0-7"
SIMULATOR_CPUS = "8-10"
SERVER_CPUS = range(11, 24)
POOL_CPUS = "24-38"
SAMPLER_CPUS = range(39, 47)
SPARE_CPU = 47
ISOLATED_GROUPS = ("user.slice", "system.slice", "init.scope", "azure.slice", "mde")
NUMA_BALANCING = Path("/proc/sys/kernel/numa_balancing")
JEMALLOC = Path("/usr/lib/x86_64-linux-gnu/libjemalloc.so.2")
ENVIRONMENT = {
    "LD_PRELOAD": str(JEMALLOC),
    # Purge freed memory on jemalloc's own threads, so that the memory shown is
    # what the server uses, not the most it ever used; latency is unchanged.
    "MALLOC_CONF": "background_thread:true,dirty_decay_ms:1000,muzzy_decay_ms:0",
    "TOKIO_WORKER_THREADS": "2",
}
AGENTS = ("azsecd", "clamscan", "clamd", "freshclam", "wdavdaemon", "mdsd", "amacoreagent")
KEEP_AWAKE = (
    "import os, sys\n"
    "os.sched_setaffinity(0, {int(sys.argv[1])})\n"
    "os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))\n"
    "while True:\n"
    "    pass\n"
)
PROGRAM_FILES = ("circuit.deq.jit.gz", "circuit.deq.bin.gz")
LARGE_FILES = (*PROGRAM_FILES, *(f"{name}.partial" for name in PROGRAM_FILES))


def log(message: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def cpu_list(text: str) -> set[int]:
    cpus = set()
    for part in text.strip().split(","):
        if part:
            first, _, last = part.partition("-")
            cpus.update(range(int(first), int(last or first) + 1))
    return cpus


def check_isolation() -> None:
    """Warn about anything outside this benchmark that may run on its CPUs."""
    for group in ISOLATED_GROUPS:
        path = Path("/sys/fs/cgroup") / group / "cpuset.cpus.effective"
        if path.exists() and cpu_list(path.read_text()) - {SPARE_CPU}:
            log(f"Warning: {group} may run on the measured CPUs; confine it to CPU {SPARE_CPU} (see the docstring)")
    for process in psutil.process_iter(["name"]):
        try:
            if process.info["name"] in AGENTS and set(process.cpu_affinity()) != {SPARE_CPU}:
                log(f"Warning: {process.info['name']} (PID {process.pid}) is not confined to CPU {SPARE_CPU}")
        except psutil.Error:
            continue
    if NUMA_BALANCING.exists() and NUMA_BALANCING.read_text().strip() != "0":
        log("Warning: automatic NUMA balancing is on; disable it (see the docstring)")


@contextmanager
def keep_awake(cpus: range) -> Iterator[None]:
    """Busy-loop at idle priority on ``cpus`` so that the VM never halts them."""
    loops = [subprocess.Popen([sys.executable, "-c", KEEP_AWAKE, str(cpu)]) for cpu in cpus]
    try:
        yield
    finally:
        for loop in loops:
            loop.terminate()
        for loop in loops:
            loop.wait()


def remove_large_files(program: Path) -> None:
    for name in LARGE_FILES:
        (program / name).unlink(missing_ok=True)


def generate(case: Path, width: int, probability: float, layers: int) -> dict:
    program = case / "program"
    summary_file = program / "program.json"
    if summary_file.exists() and all((program / name).exists() for name in PROGRAM_FILES):
        summary = json.loads(summary_file.read_text())
        if summary["layers"] == layers:
            return summary
    remove_large_files(program)
    program.mkdir(parents=True, exist_ok=True)
    needed = BYTES_PER_CNOT * (width - 1) * layers
    free = shutil.disk_usage(program).free
    if free < needed:
        raise RuntimeError(f"{free / 1e9:.0f} GB free; the program needs about {needed / 1e9:.0f} GB")
    log(f"Generating W={width} p={probability:g}: {layers} layers; {free / 1e9:.0f} GB free")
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
            check=True,
            stdout=output,
            stderr=subprocess.STDOUT,
        )
    summary = json.loads(summary_file.read_text())
    log(
        f"Generated {summary['cnots']} CNOTs: JIT {summary['bytes'] / 1e9:.1f} GB, "
        f"static {summary['static'] / 1e9:.1f} GB; {shutil.disk_usage(program).free / 1e9:.0f} GB free"
    )
    return summary


def memory(pid: int) -> dict[str, int]:
    """The resident and peak resident bytes of process `pid`."""
    fields = {}
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        name, _, value = line.partition(":")
        if name in ("VmRSS", "VmHWM"):
            fields[name] = int(value.split()[0]) * 1024
    return {"rss_bytes": fields["VmRSS"], "peak_rss_bytes": fields["VmHWM"]}


def server_error(log_file: Path) -> str:
    lines = [line for line in log_file.read_text(errors="replace").splitlines() if "panicked" in line or "failed" in line]
    return lines[-1].strip() if lines else f"see {log_file}"


def stop(processes: list[subprocess.Popen]) -> None:
    for process in processes:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def measure(
    case: Path,
    program: dict,
    bins: int,
    window: int,
    coordinator: dict | None = None,
    decoder: str = DECODER,
) -> None:
    """Decode one shot in real time; ``coordinator`` adds block-coordinator settings."""
    directory = case / "program"
    fifo = case / "samples.fifo"
    fifo.unlink(missing_ok=True)
    os.mkfifo(fifo)
    per_bin = math.ceil(program["readouts"] / bins)
    series = case / "latency-series.jsonl"
    simulator = {
        "samples_filepath": str(fifo),
        "shots": 1,
        "strict_timing": True,
        "registration_lead_seconds": REGISTRATION_LEAD_SECONDS,
        "cpus": SIMULATOR_CPUS,
        "output": str(case / "summary.json.partial"),
        "latency_series": str(series),
        "latency_series_readouts": per_bin,
        "schedule_window": window,
    }
    server = [
        sys.executable, "-m", "deq.runtime", "server",
        "--addr", "[::1]:0",
        "--decoder", decoder,
        "--decoder-config", json.dumps(
            {"pools": [{"name": "node-1", "cpus": POOL_CPUS, "max_initializations": 2, "idle_spin_us": 1_000_000}]}
        ),
        "--coordinator", "block",
        "--coordinator-config", json.dumps({"worker_threads": 6, "cpus": COORDINATOR_CPUS, **(coordinator or {})}),
        "--controller", "static",
        "--controller-config", json.dumps({"filepath": str(directory / "circuit.deq.bin.gz"), "stream_program": True}),
        "--simulator", "static",
        "--simulator-config", json.dumps(simulator),
    ]
    sampler = [
        sys.executable, "-m", "deq.runtime", "sample-jit",
        str(directory / "circuit.deq.jit.gz"), str(fifo),
        "--shots", "1", "--seed", str(SAMPLE_SEED), "--threads", str(len(SAMPLER_CPUS)), "--fixed-gauge",
    ]
    (case / "commands.json").write_text(
        json.dumps({"server": server, "sampler": sampler, "environment": ENVIRONMENT}, indent=2) + "\n"
    )
    expected_seconds = program["layers"] * program.get("blocks_per_layer", 2) * BLOCK_SECONDS
    operations = f"{program['cnots']} CNOTs" if "cnots" in program else f"{program['merges']} merges"
    log(f"Decoding {operations}, about {expected_seconds / 3600:.2f} h; {per_bin} readouts per bin")
    environment = {**os.environ, **ENVIRONMENT}
    limit = MEMORY_FRACTION * psutil.virtual_memory().total
    stopped = None
    processes: list[subprocess.Popen] = []
    with keep_awake(SERVER_CPUS), (case / "server.log").open("w") as server_log, (
        case / "sampler.log"
    ).open("w") as sampler_log, (case / "rss.jsonl").open("w") as rss_log:
        try:
            decoding = subprocess.Popen(
                server, stdout=server_log, stderr=subprocess.STDOUT, env=environment, cwd=case,
                preexec_fn=lambda: os.sched_setaffinity(0, set(SERVER_CPUS)),
            )
            processes.append(decoding)
            sampling = subprocess.Popen(
                sampler, stdout=sampler_log, stderr=subprocess.STDOUT, env=environment, cwd=case,
                preexec_fn=lambda: os.sched_setaffinity(0, set(SAMPLER_CPUS)),
            )
            processes.append(sampling)
            started = time.monotonic()
            reported = 0
            seconds, usage = 0.0, {}
            while decoding.poll() is None:
                time.sleep(POLL_SECONDS)
                try:
                    usage = memory(decoding.pid)
                except (FileNotFoundError, KeyError):
                    continue
                seconds = time.monotonic() - started
                rss_log.write(json.dumps({"seconds": seconds, **usage}) + "\n")
                rss_log.flush()
                if usage["rss_bytes"] > limit:
                    stopped = {
                        "reason": f"server memory exceeded {limit / 2**30:.0f} GiB",
                        "seconds": seconds,
                        **usage,
                    }
                    break
                if sampling.poll() not in (None, 0):
                    raise RuntimeError(f"sampler exited with {sampling.returncode}; see {case / 'sampler.log'}")
                lines = series.read_text().splitlines() if series.exists() else []
                if len(lines) > reported:
                    reported = len(lines)
                    latest = json.loads(lines[-1])
                    log(
                        f"bin {reported}/{bins} after {(time.monotonic() - started) / 3600:.2f} h: "
                        f"mean {latest['mean_us']:.0f} us, p99 {latest['p99_us']:.0f} us, "
                        f"p99.99 {latest['p9999_us']:.0f} us"
                    )
                    check_isolation()
                if time.monotonic() - started > 1.5 * expected_seconds + 3600:
                    stopped = {"reason": "decoding fell far behind the program's schedule", "seconds": seconds, **usage}
                    break
            if stopped is None and decoding.returncode:
                server_log.flush()
                stopped = {
                    "reason": server_error(case / "server.log"),
                    "seconds": time.monotonic() - started,
                    "exit_code": decoding.returncode,
                }
            if stopped is None and sampling.wait(timeout=600):
                raise RuntimeError(f"sampler exited with {sampling.returncode}; see {case / 'sampler.log'}")
        finally:
            stop(processes)
            fifo.unlink(missing_ok=True)
    if stopped is not None:
        stopped["program_seconds"] = expected_seconds
        (case / "stopped.json").write_text(json.dumps(stopped, indent=2) + "\n")
        log(f"Stopped after {stopped['seconds'] / 3600:.2f} h: {stopped['reason']}")
        return
    (case / "summary.json.partial").replace(case / "summary.json")


def run_case(directory: Path, width: int, probability: float, layers: int, keep_files: bool, decoder: str) -> None:
    case = directory / plot.case_name(width, probability)
    if (case / "summary.json").exists() or (case / "stopped.json").exists():
        log(f"{case.name} is finished; skipping")
        return
    case.mkdir(parents=True, exist_ok=True)
    for name in ("latency-series.jsonl", "rss.jsonl"):
        (case / name).unlink(missing_ok=True)
    check_isolation()
    program = generate(case, width, probability, layers)
    try:
        measure(
            case,
            program,
            CASE_BINS.get((width, probability), BINS),
            CASE_SCHEDULE_WINDOW.get((width, probability), SCHEDULE_WINDOW),
            decoder=decoder,
        )
    finally:
        if not keep_files:
            remove_large_files(case / "program")
            log(f"Removed the large program files of {case.name}")
    figure = plot.draw(case, directory / f"{case.name}.png")
    log(f"{case.name} finished; figure {figure}")


def check_decoder(parser: argparse.ArgumentParser, decoder: str) -> None:
    import deq_runtime

    if decoder == "pymatching" and not deq_runtime.HAS_PYMATCHING:
        parser.error("this deq_runtime build has no PyMatching; rebuild it with the pymatching feature")


def parse_case(text: str) -> tuple[int, float]:
    width, _, probability = text.partition(":")
    return int(width), float(probability)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--cases", type=parse_case, nargs="+", default=list(CASES),
        help="W:p pairs to run in order (default: 32:1e-5 128:1e-5 32:1e-4 128:1e-4)",
    )
    parser.add_argument("--layers", type=int, default=LAYERS, help=f"ladder layers per shot (default: {LAYERS})")
    parser.add_argument("--directory", type=Path, default=HERE, help="where cases and figures are written")
    parser.add_argument("--keep-files", action="store_true", help="keep the generated programs after decoding")
    parser.add_argument(
        "--decoder", choices=sorted(plot.DECODER_LABELS), default=DECODER, help=f"(default: {DECODER})"
    )
    arguments = parser.parse_args()
    if not JEMALLOC.exists():
        parser.error(f"{JEMALLOC} is missing; install it with: apt install libjemalloc2")
    check_decoder(parser, arguments.decoder)
    for width, probability in arguments.cases:
        run_case(
            arguments.directory.resolve(), width, probability, arguments.layers, arguments.keep_files, arguments.decoder
        )


if __name__ == "__main__":
    main()
