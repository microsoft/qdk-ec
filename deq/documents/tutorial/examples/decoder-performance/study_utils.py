"""Sample quotas, checkpoints, and guarded subprocess execution."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
import errno
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import psutil


@contextmanager
def exclusive_output(path: Path) -> Iterator[None]:
    """Hold an OS lock; retain its inode so crashes and retries cannot race unlink."""
    with path.open("a+b") as stream:
        if stream.tell() == 0:
            stream.write(b"\0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                if error.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    raise
                raise FileExistsError(f"Another process owns {path}") from error
        else:
            import fcntl

            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise FileExistsError(f"Another process owns {path}") from error
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


@contextmanager
def interrupt_on_termination() -> Iterator[None]:
    """Let CLI supervisors clean up their worker trees on SIGTERM."""
    previous = signal.getsignal(signal.SIGTERM)

    def interrupt(signum, frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise InterruptedError("Termination requested")

    signal.signal(signal.SIGTERM, interrupt)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def terminate_processes(
    processes: Iterable[psutil.Process], timeout: float = 5
) -> None:
    processes = list(processes)
    for process in processes:
        try:
            process.terminate()
        except psutil.NoSuchProcess:
            continue
    _, alive = psutil.wait_procs(processes, timeout=timeout)
    for process in alive:
        try:
            process.kill()
        except psutil.NoSuchProcess:
            continue
    psutil.wait_procs(alive, timeout=timeout)


def population(values: list[float]) -> dict:
    if any(not math.isfinite(value) or value <= 0 for value in values):
        raise ValueError("observed latency must be finite and positive")
    return {
        "latency_ms": values,
        "samples": len(values),
        "mean_ms": math.fsum(values) / len(values) if values else None,
    }


def sampling_plan(widths: list[int], layers: int) -> list[dict[str, int]]:
    if layers < 1 or not widths or any(width < 1 for width in widths):
        raise ValueError("the study needs positive layers and widths >= 1")
    if len(set(widths)) != len(widths):
        raise ValueError("study widths must be distinct")
    rows = []
    for width in widths:
        # Each ladder CNOT reads the ZZ parity, the XX parity, and its ancilla.
        intermediate = 3 * (width - 1) * layers
        shots = max(
            math.ceil(100 / width),
            math.ceil(1001 / intermediate) if intermediate else 0,
        )
        rows.append(
            {
                "width": width,
                "shots": shots,
                "intermediate": shots * intermediate,
                "final": shots * width,
            }
        )
    return rows


def thread_plan() -> dict:
    """Return the runtime's thread placement and coordinator defaults for this machine."""
    result = subprocess.run(
        [sys.executable, "-m", "deq.runtime", "thread-plan"],
        check=True,
        capture_output=True,
        text=True,
        cwd=Path(__file__).resolve().parent,
    )
    return json.loads(result.stdout)


@contextmanager
def keep_awake(cpus: Iterable[int]) -> Iterator[None]:
    """Busy-loop at idle priority on ``cpus``, so that the OS never halts them.

    Threads that wake on a halted virtual CPU wait for it to resume; the loops
    yield to every other thread.
    """
    script = (
        "import os, sys\n"
        "os.sched_setaffinity(0, {int(sys.argv[1])})\n"
        "os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))\n"
        "while True:\n"
        "    pass\n"
    )
    loops = [subprocess.Popen([sys.executable, "-c", script, str(cpu)]) for cpu in cpus]
    try:
        yield
    finally:
        for loop in loops:
            loop.terminate()
        for loop in loops:
            loop.wait()


def save_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def run_process(
    command: list[str],
    log: Path,
    *,
    memory_gib: float,
    timeout_seconds: float,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
) -> dict[str, float]:
    """Run one task, monitoring its whole process tree and cleaning up on failure."""
    if any(
        not math.isfinite(value) or value <= 0
        for value in (memory_gib, timeout_seconds)
    ):
        raise ValueError("memory and timeout limits must be positive and finite")
    started = time.monotonic()
    peak = 0
    tracked: set[psutil.Process] = set()
    with log.open("w") as stream, subprocess.Popen(
        command, stdout=stream, stderr=subprocess.STDOUT, cwd=cwd, env=env
    ) as process:
        try:
            root = psutil.Process(process.pid)
        except psutil.NoSuchProcess:
            process.wait()
            root = None
        if root is not None:
            tracked.add(root)
        try:
            while process.poll() is None:
                try:
                    if root is not None:
                        tracked.update(root.children(recursive=True))
                except psutil.NoSuchProcess:
                    pass  # The root can exit between poll() and the process-tree query.
                resident = 0
                for child in tuple(tracked):
                    try:
                        resident += child.memory_info().rss
                    except psutil.NoSuchProcess:
                        tracked.discard(child)
                peak = max(peak, resident)
                if resident > memory_gib * 2**30:
                    raise MemoryError(
                        f"process tree exceeded {memory_gib:g} GiB; see {log}"
                    )
                if time.monotonic() - started > timeout_seconds:
                    raise TimeoutError(
                        f"task exceeded {timeout_seconds:g} seconds; see {log}"
                    )
                time.sleep(0.1)
            if process.returncode:
                raise RuntimeError(f"task exited with {process.returncode}; see {log}")
        finally:
            terminate_processes(tracked)
            process.wait()
    return {"peak_rss_gib": peak / 2**30, "wall_seconds": time.monotonic() - started}
