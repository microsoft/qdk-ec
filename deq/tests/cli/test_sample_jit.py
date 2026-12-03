"""Statistical and exact checks of ``deq_runtime.sample_jit`` and ``deq sample --fast-dem``."""

import gzip
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import stim

deq_runtime = pytest.importorskip("deq_runtime")

import deq.cli.sample as sample_cli
from deq.circuit.parser import parse_file
from deq.cli.simulate import simulate__timing
from deq.cli.jit import _annotate_stim_with_detectors, _stim_path_for, jit_compile_program_to_file
from deq.cli.util import parse_bits
from deq.transpiler.jit_library_builder import build_jit_library

REP_DEQ = Path(__file__).resolve().parents[1] / "circuit" / "repetition_code" / "repetition_code_d3.deq"


TIMED_MEMORY = """PROGRAM MemoryExperiment {
    @START(at=0.001,duration=0.001)
    PrepareZ 0
    @START(at=0.002,duration=0.001)
    FTSyndrome 0
    @START(at=0.003,duration=0.001)
    MeasureZ 0
    ASSERT_EQ rec[-1] 0
}"""


def compile_program(directory: Path, probability: float, *, timed: bool = False) -> tuple[str, stim.Circuit]:
    source = directory / "circuit.deq"
    text = REP_DEQ.read_text().replace("X_ERROR(0.05)", f"X_ERROR({probability})")
    if timed:
        untimed_memory = text[text.index("PROGRAM MemoryExperiment {"):]
        text = text.replace(untimed_memory[: untimed_memory.index("}") + 1], TIMED_MEMORY)
    source.write_text(text)
    merged = parse_file(str(source))
    library = build_jit_library(merged)
    jit_path = str(directory / "circuit.deq.jit")
    assertions = jit_compile_program_to_file(library, merged, jit_path, program="MemoryExperiment")
    _annotate_stim_with_detectors(library, _stim_path_for(jit_path), assertions)
    return jit_path, stim.Circuit.from_file(_stim_path_for(jit_path))


def detection_events(
    directory: Path, jit_path: str, circuit: stim.Circuit, shots: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    output = directory / f"samples-{seed}.b8"
    summary = deq_runtime.sample_jit(jit_path, output, seed=seed, shots=shots)
    assert summary["shots"] == shots
    assert summary["measurements_per_shot"] == circuit.num_measurements
    measurements = stim.read_shot_data_file(
        path=str(output), format="b8", num_measurements=circuit.num_measurements
    )
    return circuit.compile_m2d_converter().convert(measurements=measurements, separate_observables=True)


def test_noiseless_samples_satisfy_every_check_and_assertion(tmp_path: Path) -> None:
    jit_path, circuit = compile_program(tmp_path, 0)
    assert circuit.num_detectors > 0 and circuit.num_observables > 0
    detectors, observables = detection_events(tmp_path, jit_path, circuit, 64, seed=3)
    assert not detectors.any()
    assert not observables.any()


def test_noisy_samples_match_stim_statistics(tmp_path: Path) -> None:
    jit_path, circuit = compile_program(tmp_path, 0.05)
    shots = 20_000
    detectors, observables = detection_events(tmp_path, jit_path, circuit, shots, seed=7)
    repeated, _ = detection_events(tmp_path, jit_path, circuit, shots, seed=7)
    assert np.array_equal(detectors, repeated)
    expected_detectors, expected_observables = circuit.compile_detector_sampler(seed=7).sample(
        shots, separate_observables=True
    )
    for actual, expected in ((detectors, expected_detectors), (observables, expected_observables)):
        rate, expected_rate = actual.mean(axis=0), expected.mean(axis=0)
        pooled = (rate + expected_rate) / 2
        scale = np.sqrt(np.maximum(pooled * (1 - pooled), 1e-4) * 2 / shots)
        assert np.all(np.abs(rate - expected_rate) < 5 * scale)
    pairs = detectors[:, :-1] & detectors[:, 1:]
    expected_pairs = expected_detectors[:, :-1] & expected_detectors[:, 1:]
    assert abs(pairs.mean() - expected_pairs.mean()) < 5 * np.sqrt(expected_pairs.mean() / (shots * pairs.shape[1]))


@pytest.mark.parametrize("name", ["samples.b8", "samples.b8.gz"])
def test_samples_do_not_depend_on_the_thread_count(tmp_path: Path, name: str) -> None:
    jit_path, _ = compile_program(tmp_path, 0.05, timed=True)
    outputs = []
    for threads in (1, 2, 7):
        output = tmp_path / f"{threads}-{name}"
        deq_runtime.sample_jit(jit_path, output, seed=11, shots=50, threads=threads)
        outputs.append(output.read_bytes())
    assert outputs[0] == outputs[1] == outputs[2]


def test_missing_program_is_rejected(tmp_path: Path) -> None:
    jit_path = tmp_path / "missing.deq.jit"
    with pytest.raises(ValueError, match="I/O error"):
        deq_runtime.sample_jit(jit_path, tmp_path / "out.b8", seed=1)


def run_sample_cli(*arguments: object) -> str:
    return subprocess.run(
        [sys.executable, "-m", "deq", "sample", *map(str, arguments)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def parse_hex_rows(printed: str, num_measurements: int) -> np.ndarray:
    return np.array([parse_bits(row, num_measurements) for row in printed.split()], dtype=bool)


def test_fast_dem_cli_streams_gzip_library_to_b8_and_hex(tmp_path: Path) -> None:
    jit_path, circuit = compile_program(tmp_path, 0.05)
    compressed = tmp_path / "circuit.deq.jit.gz"
    compressed.write_bytes(gzip.compress(Path(jit_path).read_bytes()))
    reference = tmp_path / "reference.b8"
    deq_runtime.sample_jit(jit_path, reference, seed=5, shots=100)

    output = tmp_path / "cli.b8"
    summary = json.loads(run_sample_cli(compressed, "--fast-dem", "--b8", output, "--seed", 5, "--shots", 100))
    assert summary["shots"] == 100
    assert output.read_bytes() == reference.read_bytes()

    printed = run_sample_cli(compressed, "--fast-dem", "--seed", 5, "--shots", 100)
    expected = stim.read_shot_data_file(
        path=str(reference), format="b8", num_measurements=circuit.num_measurements
    )
    assert np.array_equal(parse_hex_rows(printed, circuit.num_measurements), expected)


def test_fast_dem_cli_writes_compressed_fixed_gauge_samples(tmp_path: Path) -> None:
    jit_path, _ = compile_program(tmp_path, 0.05)
    reference = tmp_path / "reference.b8"
    deq_runtime.sample_jit(jit_path, reference, seed=5, shots=100, fixed_gauge=True)
    output = tmp_path / "cli.b8.gz"
    run_sample_cli(jit_path, "--fast-dem", "--fixed-gauge", "--b8", output, "--seed", 5, "--shots", 100)
    assert gzip.decompress(output.read_bytes()) == reference.read_bytes()


def test_fast_dem_cli_compiles_deq_input(tmp_path: Path) -> None:
    _, circuit = compile_program(tmp_path, 0)
    output = tmp_path / "samples.b8"
    run_sample_cli(
        tmp_path / "circuit.deq", "--program", "MemoryExperiment", "--fast-dem",
        "--b8", output, "--seed", 2, "--shots", 16, "--jobs", 1,
    )
    measurements = stim.read_shot_data_file(
        path=str(output), format="b8", num_measurements=circuit.num_measurements
    )
    detectors, observables = circuit.compile_m2d_converter().convert(
        measurements=measurements, separate_observables=True
    )
    assert not detectors.any()
    assert not observables.any()


def test_b8_output_of_stim_input_matches_printed_samples(tmp_path: Path) -> None:
    circuit_path = tmp_path / "circuit.stim"
    circuit_path.write_text("X_ERROR(0.3) 0 1 2 3 4 5 6 7 8\nM 0 1 2 3 4 5 6 7 8\n")
    output = tmp_path / "samples.b8"
    summary = json.loads(run_sample_cli(circuit_path, "--b8", output, "--seed", 3, "--shots", 50))
    assert summary == {"shots": 50, "measurements_per_shot": 9}
    written = stim.read_shot_data_file(path=str(output), format="b8", num_measurements=9)
    printed = run_sample_cli(circuit_path, "--seed", 3, "--shots", 50)
    assert np.array_equal(written, parse_hex_rows(printed, 9))
    compressed = tmp_path / "samples.b8.gz"
    run_sample_cli(circuit_path, "--b8", compressed, "--seed", 3, "--shots", 50)
    assert gzip.decompress(compressed.read_bytes()) == output.read_bytes()


def test_fast_dem_and_qdk_b8_do_not_require_python_stim(tmp_path: Path) -> None:
    jit_path, circuit = compile_program(tmp_path, 0)
    circuit_path = tmp_path / "padding.stim"
    circuit_path.write_text("MPAD 1 0 1\n", encoding="utf-8")
    output = tmp_path / "padding.b8"
    script = """
import builtins
import sys
original_import = builtins.__import__
def blocked(name, *args, **kwargs):
    if name == "stim" or name.startswith("stim."):
        raise ImportError("stim intentionally unavailable")
    return original_import(name, *args, **kwargs)
builtins.__import__ = blocked
from deq.cli.sample import sample
from deq.misc import parse_bits
records = sample(sys.argv[1], fast_dem=True, shots=2, seed=3, jobs=1)
assert len(records) == 2
assert all(len(parse_bits(record, int(sys.argv[2]))) == int(sys.argv[2]) for record in records)
sample(sys.argv[3], shots=2, seed=3, b8=sys.argv[4])
"""
    subprocess.run(
        [sys.executable, "-c", script, jit_path, str(circuit.num_measurements), str(circuit_path), str(output)],
        check=True, capture_output=True, text=True,
    )
    assert output.read_bytes() == b"\x05\x05"


@pytest.mark.parametrize(
    ("files", "options", "message"),
    [
        (("circuit.deq.jit.gz",), {}, "--fast-dem"),
        (("circuit.deq.jit",), {"fast_dem": True, "noiseless": True}, "--noiseless"),
        (("circuit.stim",), {"fixed_gauge": True}, "--fixed-gauge"),
        (("circuit.stim",), {"fast_dem": True}, "not .stim"),
        (("circuit.deq.jit",), {"fast_dem": True, "program": "Main"}, "embeds its program"),
        (("circuit.deq",), {"fast_dem": True}, "--program is required"),
        (("circuit.stim",), {"interpret": True, "b8": "out.b8"}, "--interpret cannot"),
    ],
)
def test_sample_rejects_inapplicable_options(files: tuple[str, ...], options: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        sample_cli.sample(*files, **options)


def decode_with_simulate_timing(capsys, jit_path: str, samples: Path, decoder: str) -> tuple[int, int]:
    simulate__timing(jit_path, str(samples), decoder=decoder)
    printed = capsys.readouterr().out
    assert printed.count("[stream] shot") == 40
    shots = re.search(r"Shots:\s+(\d+)", printed)
    errors = re.search(r"Logical errors:\s+(\d+)", printed)
    assert shots and errors, printed
    return int(shots.group(1)), int(errors.group(1))


def test_simulate_timing_decodes_every_shot_in_the_file(tmp_path: Path, capsys) -> None:
    jit_path, _ = compile_program(tmp_path, 0.05, timed=True)
    samples = tmp_path / "samples.b8"
    deq_runtime.sample_jit(jit_path, samples, seed=4, shots=40)
    mwpm_shots, mwpm_errors = decode_with_simulate_timing(capsys, jit_path, samples, "mwpm")
    naive_shots, naive_errors = decode_with_simulate_timing(capsys, jit_path, samples, "naive")
    assert mwpm_shots == naive_shots == 40
    assert mwpm_errors < naive_errors
    compressed = tmp_path / "samples.b8.gz"
    compressed.write_bytes(gzip.compress(samples.read_bytes()))
    assert decode_with_simulate_timing(capsys, jit_path, compressed, "mwpm") == (40, mwpm_errors)
    with pytest.raises(ValueError, match="holds 40 shots, fewer than the requested 41"):
        simulate__timing(jit_path, str(samples), shots=41)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"untimed": True, "registration_lead_seconds": 0.1}, "timed delivery"),
        ({"shots": -1}, "non-negative"),
    ],
)
def test_simulate_timing_rejects_inapplicable_options(options: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        simulate__timing("circuit.deq.jit", **{"samples": "s.b8", **options})
