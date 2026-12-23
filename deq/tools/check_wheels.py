"""Install deq from local wheels in a fresh environment and run it end to end.

Given directories that contain built wheels (searched recursively), this
creates a virtual environment outside the checkout and installs the deq,
deqagram, deq-runtime, binar, and paulimer wheels found there, without extras;
QDK and the other dependencies come from the configured package index. It then
checks that neither the optional ``stim`` nor ``grpc`` packages were installed
and runs a small repetition-code memory through the public CLI and Python API
with the default QDK sampler, and with the Stim sampler built into
``deq_runtime`` when the wheel is expected to include it.

Example::

    python deq/tools/check_wheels.py target/wheels --expect-stim
"""

import argparse
from email.parser import BytesParser
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from urllib.parse import urlparse
from urllib.request import url2pathname
import venv
from zipfile import ZipFile


REQUIRED_DISTRIBUTIONS = ("deq", "deqagram", "deq-runtime")
LOCAL_DISTRIBUTIONS = (*REQUIRED_DISTRIBUTIONS, "binar", "paulimer")
PROGRAM = "MemoryExperiment"
MEASUREMENTS_PER_SHOT = 9
SHOTS = 100
COMMAND_TIMEOUT_SECONDS = 900

MEMORY_EXPERIMENT = """\
CODE RepetitionCode [[3,1,1]] {
    LOGICAL X0*X1*X2 Z0
    STABILIZER Z0*Z1 Z1*Z2
}

GADGET PrepareZ {
    R 0 1 2
    X_ERROR(PROBABILITY) 0 1 2
    OUTPUT RepetitionCode 0 1 2
}

GADGET Syndrome {
    INPUT RepetitionCode 0 2 4
    X_ERROR(PROBABILITY) 0 2 4
    R 1 3
    CX 0 1 2 3
    CX 2 1 4 3
    X_ERROR(PROBABILITY) 1 3
    M 1 3
    OUTPUT RepetitionCode 0 2 4
}

COMPOSE FTSyndrome {
    INPUT RepetitionCode 0
    REPEAT 3 {
        Syndrome 0
    }
    OUTPUT RepetitionCode 0
}

GADGET MeasureZ {
    INPUT RepetitionCode 0 1 2
    X_ERROR(PROBABILITY) 0 1 2
    M 0 1 2
    READOUT rec[-3]
}

PROGRAM MemoryExperiment {
    @START(at=0.001,duration=0.001)
    PrepareZ 0
    @START(at=0.002,duration=0.001)
    FTSyndrome 0
    @START(at=0.003,duration=0.001)
    MeasureZ 0
    ASSERT_EQ rec[-1] 0
}
"""

API_PROBE = """
import importlib.metadata
import importlib.util
import json
import sys
from pathlib import Path

environment = Path(sys.argv[1]).resolve()
expected = json.loads(sys.argv[2])
source = Path(sys.argv[3]).read_text(encoding="utf-8")

import deq
import deq.cli
import deq.sampler
import deq_runtime
import deqagram
from deq.proto import deq_jit_pb2, simulator_pb2
from deq.runtime import Sampler

for module in (deq, deq_runtime, deqagram):
    location = Path(module.__file__).resolve()
    assert location.is_relative_to(environment), f"{module.__name__} imported from {location}"
for name, version in expected["versions"].items():
    installed = importlib.metadata.version(name)
    assert installed == version, f"{name} {installed} is installed, expected {version}"
assert deq.__version__ == expected["versions"]["deq"], deq.__version__
assert deq_runtime.HAS_STIM is expected["has_stim"], f"deq_runtime.HAS_STIM is {deq_runtime.HAS_STIM}"
for optional in ("stim", "grpc", "grpc_tools"):
    assert importlib.util.find_spec(optional) is None, f"the optional {optional} package is installed"

sampler = Sampler.from_source(source, expected["program"], seed=11)
measurements = sum(sampler.partition)
assert measurements == expected["measurements"], sampler.partition
shots = sampler.sample(8)
assert len(shots) == 8, len(shots)
for shot in shots:
    assert shot.outcomes.size == measurements, shot
    assert not any(shot.outcomes.data), shot

blobs = deq_runtime.Sampler(sampler.circuit, seed=11).sample(5)
assert len(blobs) == 5, len(blobs)
for blob in blobs:
    shot = simulator_pb2.ShotSample.FromString(blob)
    assert shot.outcomes.size == measurements, shot
    assert not any(shot.outcomes.data), shot

print("deq", deq.__version__, "from", Path(deq.__file__).resolve().parent)
print("deq_runtime HAS_STIM:", deq_runtime.HAS_STIM, "from", Path(deq_runtime.__file__).resolve())
print("Default deq.runtime.Sampler and deq_runtime.Sampler shots have", measurements, "measurements")
"""


class CheckFailure(Exception):
    pass


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def wheel_directories(roots: list[Path]) -> list[Path]:
    """Every directory below ``roots`` that contains a wheel."""
    wheels = [wheel.resolve() for root in roots for wheel in root.rglob("*.whl")]
    if not wheels:
        raise CheckFailure(f"No wheels in {', '.join(map(str, roots))}")
    names = [wheel.name for wheel in wheels]
    if duplicates := sorted({name for name in names if names.count(name) > 1}):
        raise CheckFailure(f"Wheels found in more than one directory: {', '.join(duplicates)}")
    return sorted({wheel.parent for wheel in wheels})


def local_versions(directories: list[Path]) -> dict[str, str]:
    """Map each local distribution found in ``directories`` to its wheel version."""
    versions: dict[str, set[str]] = {}
    for directory in directories:
        for wheel in sorted(directory.glob("*.whl")):
            with ZipFile(wheel) as archive:
                metadata_name = next(
                    name for name in archive.namelist() if name.endswith(".dist-info/METADATA")
                )
                metadata = BytesParser().parsebytes(archive.read(metadata_name))
            name = normalize(metadata["Name"])
            if name in LOCAL_DISTRIBUTIONS:
                versions.setdefault(name, set()).add(metadata["Version"])
    missing = [name for name in REQUIRED_DISTRIBUTIONS if name not in versions]
    if missing:
        raise CheckFailure(f"No {', '.join(missing)} wheel in {', '.join(map(str, directories))}")
    conflicting = {name: sorted(found) for name, found in versions.items() if len(found) > 1}
    if conflicting:
        raise CheckFailure(f"Wheels with more than one version: {conflicting}")
    return {name: found.pop() for name, found in versions.items()}


def run(
    command: list[str], cwd: Path, *, check: bool = True, capture: bool = True,
) -> "subprocess.CompletedProcess[str]":
    """Run ``command``, echoing its output; ``capture=False`` streams it without a timeout."""
    shown = " ".join("<script>" if "\n" in argument else argument for argument in command)
    print(f"$ {shown}", flush=True)
    started = time.monotonic()
    environment = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    result = subprocess.run(
        command, cwd=cwd, env=environment, stdin=subprocess.DEVNULL, capture_output=capture,
        text=True, encoding="utf-8", errors="replace",
        timeout=COMMAND_TIMEOUT_SECONDS if capture else None,
    )
    if capture:
        print(result.stdout, end="")
        print(result.stderr, end="", file=sys.stderr, flush=True)
    print(f"(exit {result.returncode} after {time.monotonic() - started:.1f}s)", flush=True)
    if check and result.returncode:
        raise CheckFailure(f"Command failed with exit code {result.returncode}: {shown}")
    return result


def pip_install(interpreter: Path, root: Path, name: str, *arguments: str) -> dict[str, str]:
    """Run ``pip install`` in the environment; map each installed distribution to its source."""
    report_path = root / f"{name}-report.json"
    run(
        [sys.executable, "-m", "pip", "--python", str(interpreter), "install",
         "--disable-pip-version-check", "--no-input", "--report", str(report_path), *arguments],
        root, capture=False,
    )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    sources = {}
    for item in report["install"]:
        distribution = normalize(item["metadata"]["name"])
        sources[distribution] = item["download_info"]["url"]
        print(f"  {distribution} {item['metadata']['version']}: {sources[distribution]}")
    return sources


def install(interpreter: Path, directories: list[Path], versions: dict[str, str], root: Path) -> None:
    """Install the local wheels, then their remaining dependencies from the index.

    pip treats a local wheel and an index file with the same version as
    interchangeable, so the local distributions are installed first without
    the index and kept by the second, resolving install.
    """
    find_links = [argument for directory in directories for argument in ("--find-links", str(directory))]
    pins = [f"{name}=={version}" for name, version in sorted(versions.items())]
    local = pip_install(interpreter, root, "local", "--no-index", "--no-deps", *find_links, *pins)
    for name in versions:
        url = local.get(name, "")
        location = Path(url2pathname(urlparse(url).path)).resolve() if url.startswith("file:") else None
        if location is None or location.suffix != ".whl" or location.parent not in directories:
            raise CheckFailure(f"{name} was installed from {url or 'nowhere'}, not a local wheel")
    dependencies = pip_install(interpreter, root, "dependencies", *pins)
    if replaced := sorted(set(versions) & set(dependencies)):
        raise CheckFailure(f"Resolving dependencies replaced the local {', '.join(replaced)}")
    built = sorted(name for name, url in dependencies.items() if not url.endswith(".whl"))
    if built:
        print(f"Built from source distributions: {', '.join(built)}")


def report_value(output: str, label: str) -> int:
    match = re.search(rf"^\s*{label}:\s+(\d+)\s*$", output, re.MULTILINE)
    if match is None:
        raise CheckFailure(f"No '{label}:' line in the simulation report")
    return int(match.group(1))


def simulate(deq: Path, root: Path, source: Path, *options: str) -> int:
    """Run ``deq simulate ler`` and return the number of logical errors."""
    result = run(
        [str(deq), "simulate", "ler", str(source), "--program", PROGRAM,
         "--shots", str(SHOTS), "--errors", str(SHOTS), "--batch-size", str(SHOTS // 2),
         "--decoder", "mwpm", "--seed", "7", "--jobs", "1", *options],
        root,
    )
    shots = report_value(result.stdout, "Shots")
    failed = report_value(result.stdout, "Failed shots")
    if shots != SHOTS or failed:
        raise CheckFailure(f"Expected {SHOTS} successful shots, got {shots} with {failed} failed")
    return report_value(result.stdout, "Logical errors")


def check_program(environment: Path, root: Path, versions: dict[str, str], has_stim: bool) -> None:
    interpreter = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    deq = environment / ("Scripts/deq.exe" if os.name == "nt" else "bin/deq")
    noiseless = root / "noiseless.deq"
    noiseless.write_text(MEMORY_EXPERIMENT.replace("PROBABILITY", "0"), encoding="utf-8")
    noisy = root / "noisy.deq"
    noisy.write_text(MEMORY_EXPERIMENT.replace("PROBABILITY", "0.02"), encoding="utf-8")

    expected = {
        "versions": versions, "has_stim": has_stim,
        "program": PROGRAM, "measurements": MEASUREMENTS_PER_SHOT,
    }
    run([str(interpreter), "-I", "-c", API_PROBE, str(environment), json.dumps(expected), str(noiseless)], root)

    shots = 16
    samples = root / "samples.b8"
    result = run(
        [str(deq), "sample", str(noiseless), "--program", PROGRAM,
         "--shots", str(shots), "--seed", "3", "--jobs", "1", "--b8", str(samples)],
        root,
    )
    summary = json.loads(result.stdout.strip().splitlines()[-1])
    if summary != {"shots": shots, "measurements_per_shot": MEASUREMENTS_PER_SHOT}:
        raise CheckFailure(f"Unexpected deq sample summary {summary}")
    data = samples.read_bytes()
    if len(data) != shots * ((MEASUREMENTS_PER_SHOT + 7) // 8) or any(data):
        raise CheckFailure(f"Unexpected noiseless samples {data.hex()}")

    if errors := simulate(deq, root, noiseless):
        raise CheckFailure(f"The noiseless QDK simulation reported {errors} logical errors")
    if (errors := simulate(deq, root, noisy)) > SHOTS // 4:
        raise CheckFailure(f"The noisy QDK simulation reported {errors}/{SHOTS} logical errors")
    if has_stim:
        if (errors := simulate(deq, root, noisy, "--sampler", "stim")) > SHOTS // 4:
            raise CheckFailure(f"The noisy Stim simulation reported {errors}/{SHOTS} logical errors")
    else:
        result = run(
            [str(deq), "simulate", "ler", str(noiseless), "--program", PROGRAM,
             "--shots", "1", "--sampler", "stim"],
            root, check=False,
        )
        if result.returncode == 0 or "built without it" not in result.stdout + result.stderr:
            raise CheckFailure("--sampler stim did not report that deq_runtime lacks Stim")


def check_wheels(roots: list[Path], has_stim: bool) -> None:
    started = time.monotonic()
    directories = wheel_directories(roots)
    versions = local_versions(directories)
    print("Local wheels:", ", ".join(f"{name} {version}" for name, version in sorted(versions.items())))
    with tempfile.TemporaryDirectory(prefix="deq-wheels-", ignore_cleanup_errors=True) as temporary:
        root = Path(temporary).resolve()
        environment = root / "env"
        venv.create(environment, with_pip=False)
        interpreter = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        install(interpreter, directories, versions, root)
        check_program(environment, root, versions, has_stim)
    print(f"Verified deq {versions['deq']} end to end in {time.monotonic() - started:.0f}s")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "directories", nargs="+", type=Path,
        help="directories searched recursively for the wheels to install",
    )
    parser.add_argument(
        "--expect-stim", action=argparse.BooleanOptionalAction, required=True,
        help="whether deq_runtime must include the Stim sampler",
    )
    arguments = parser.parse_args()
    try:
        check_wheels(arguments.directories, arguments.expect_stim)
    except CheckFailure as failure:
        print(f"error: {failure}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
