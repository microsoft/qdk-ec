"""Statistical and exact checks of ``deq_runtime.sample_jit``, ``JitCompiledSampler`` and
``deq sample --simulator jit``."""

import gzip
import json
import re
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import stim

deq_runtime = pytest.importorskip("deq_runtime")

import deq.cli.sample as sample_cli
from deq.circuit.parser import parse_file
from deq.cli.simulate import simulate__ler, simulate__timing
from deq.cli.jit import _annotate_stim_with_detectors, _stim_path_for, jit_compile_program_to_file
from deq.cli.util import parse_bits
from deq.misc import pack_bits
from deq.sampler import JitCompiledSampler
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


def compile_source(directory: Path, text: str, program: str) -> tuple[str, stim.Circuit]:
    source = directory / "circuit.deq"
    source.write_text(text)
    merged = parse_file(str(source))
    library = build_jit_library(merged)
    jit_path = str(directory / "circuit.deq.jit")
    assertions = jit_compile_program_to_file(library, merged, jit_path, program=program)
    _annotate_stim_with_detectors(library, _stim_path_for(jit_path), assertions)
    return jit_path, stim.Circuit.from_file(_stim_path_for(jit_path))


def compile_program(directory: Path, probability: float, *, timed: bool = False) -> tuple[str, stim.Circuit]:
    text = REP_DEQ.read_text().replace("X_ERROR(0.05)", f"X_ERROR({probability})")
    if timed:
        untimed_memory = text[text.index("PROGRAM MemoryExperiment {"):]
        text = text.replace(untimed_memory[: untimed_memory.index("}") + 1], TIMED_MEMORY)
    return compile_source(directory, text, "MemoryExperiment")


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


def assert_rates_match(actual: np.ndarray, expected: np.ndarray, label: str = "") -> None:
    """Assert that each column's rate in two equally sized boolean samples agrees within 5 binomial sigmas."""
    trials = len(actual)
    rate, expected_rate = actual.mean(axis=0), expected.mean(axis=0)
    pooled = (rate + expected_rate) / 2
    scale = np.sqrt(np.maximum(pooled * (1 - pooled), 1e-4) * 2 / trials)
    assert np.all(np.abs(rate - expected_rate) < 5 * scale), f"{label}: sampled {rate}, Stim {expected_rate}"


def test_noisy_samples_match_stim_statistics(tmp_path: Path) -> None:
    jit_path, circuit = compile_program(tmp_path, 0.05)
    shots = 20_000
    detectors, observables = detection_events(tmp_path, jit_path, circuit, shots, seed=7)
    repeated, _ = detection_events(tmp_path, jit_path, circuit, shots, seed=7)
    assert np.array_equal(detectors, repeated)
    expected_detectors, expected_observables = circuit.compile_detector_sampler(seed=7).sample(
        shots, separate_observables=True
    )
    assert_rates_match(detectors, expected_detectors)
    assert_rates_match(observables, expected_observables)
    pairs = detectors[:, :-1] & detectors[:, 1:]
    expected_pairs = expected_detectors[:, :-1] & expected_detectors[:, 1:]
    assert abs(pairs.mean() - expected_pairs.mean()) < 5 * np.sqrt(expected_pairs.mean() / (shots * pairs.shape[1]))


BELL_PAIRS = 7
PAULI_CHANNEL_2_PROBABILITIES = ", ".join(f"{0.01 + 0.004 * index:g}" for index in range(1, 16))
CORRELATED_CHANNELS = {
    "PAULI_CHANNEL_1": ((0,), False),
    "PAULI_CHANNEL_2": ((1, 2), False),
    "DEPOLARIZE2": ((3, 4), False),
    "DEPOLARIZE1": ((5,), False),
    "CORRELATED_ERROR_CHAIN": ((6,), True),
}
"""The Bell pairs each channel acts on, and whether it also flips the copy's logical qubit."""
# 64 copies in one gadget give 64,000 trials per channel from 1,000 shots.
CORRELATED_COPIES = 64
CORRELATED_SHOTS = 1_000


def correlated_noise(offset: int) -> list[str]:
    """Noise on one copy of the Bell pairs, whose ZZ and XX checks reveal the X and Z parts of an error.

    Every alternative of a channel flips a different set of checks, so sampling the alternatives
    independently instead of exclusively changes the joint check statistics.
    """
    pair = [offset + 2 * index for index in range(BELL_PAIRS)]
    logical = offset + 2 * BELL_PAIRS
    return [
        f"PAULI_CHANNEL_1(0.1, 0.15, 0.2) {pair[0]}",
        f"PAULI_CHANNEL_2({PAULI_CHANNEL_2_PROBABILITIES}) {pair[1]} {pair[2]}",
        f"DEPOLARIZE2(0.3) {pair[3]} {pair[4]}",
        f"DEPOLARIZE1(0.3) {pair[5]}",
        f"E(0.1) X{pair[6]} X{logical}",
        f"ELSE_CORRELATED_ERROR(0.2) Z{pair[6]}",
        f"ELSE_CORRELATED_ERROR(0.25) X{logical}",
    ]


def compile_correlated_noise(directory: Path, copies: int) -> tuple[str, stim.Circuit]:
    """Compile one gadget holding independent copies of every channel, so each shot samples many faults."""
    offsets = [copy * (2 * BELL_PAIRS + 1) for copy in range(copies)]
    pairs = [offset + 2 * index for offset in offsets for index in range(BELL_PAIRS)]
    logicals = [offset + 2 * BELL_PAIRS for offset in offsets]

    def join(values) -> str:
        return " ".join(map(str, values))

    body = [
        f"RX {join(pairs)}",
        f"R {join(pair + 1 for pair in pairs)} {join(logicals)}",
        f"CX {join(qubit for pair in pairs for qubit in (pair, pair + 1))}",
        *(line for offset in offsets for line in correlated_noise(offset)),
        "MPP " + " ".join(f"Z{pair}*Z{pair + 1} X{pair}*X{pair + 1}" for pair in pairs),
        f"M {join(logicals)}",
        *(f"READOUT rec[{copy - copies}]" for copy in range(copies)),
    ]
    assertions = [f"ASSERT_EQ rec[{copy - copies}] 0" for copy in range(copies)]
    program = ["PROGRAM CorrelatedNoiseExperiment {", "CorrelatedNoise ()", *assertions, "}"]
    text = "\n".join(["GADGET CorrelatedNoise {", *body, "}", *program])
    return compile_source(directory, text, "CorrelatedNoiseExperiment")


def detector_measurements(circuit: stim.Circuit) -> list[int]:
    """The measurement that each single-measurement detector of ``circuit`` reads."""
    measured, found = 0, []
    for instruction in circuit.flattened():
        if instruction.name == "DETECTOR":
            [target] = instruction.targets_copy()
            found.append(measured + target.value)
        else:
            measured += instruction.num_measurements
    return found


def channel_outcomes(
    circuit: stim.Circuit, copies: int, detectors: np.ndarray, observables: np.ndarray
) -> dict[str, np.ndarray]:
    """Each channel's check and logical flips, with one row per shot and copy."""
    column = {measurement: detector for detector, measurement in enumerate(detector_measurements(circuit))}
    outcomes = {}
    for name, (pairs, flips_logical) in CORRELATED_CHANNELS.items():
        per_copy = []
        for copy in range(copies):
            checks = [column[2 * (copy * BELL_PAIRS + pair) + basis] for pair in pairs for basis in (0, 1)]
            flips = [detectors[:, checks]]
            if flips_logical:
                flips.append(observables[:, [copy]])
            per_copy.append(np.concatenate(flips, axis=1))
        outcomes[name] = np.concatenate(per_copy)
    return outcomes


def flip_patterns(outcomes: np.ndarray) -> np.ndarray:
    """One-hot encoding of each row's joint flip pattern."""
    index = outcomes.astype(np.int64) @ (1 << np.arange(outcomes.shape[1]))
    return np.eye(1 << outcomes.shape[1], dtype=bool)[index]


@pytest.fixture(scope="module")
def correlated_samples(tmp_path_factory) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    directory = tmp_path_factory.mktemp("correlated")
    jit_path, circuit = compile_correlated_noise(directory, CORRELATED_COPIES)
    sampled = detection_events(directory, jit_path, circuit, CORRELATED_SHOTS, seed=13)
    expected = circuit.compile_detector_sampler(seed=13).sample(CORRELATED_SHOTS, separate_observables=True)
    return (
        channel_outcomes(circuit, CORRELATED_COPIES, *sampled),
        channel_outcomes(circuit, CORRELATED_COPIES, *expected),
    )


@pytest.mark.parametrize("channel", CORRELATED_CHANNELS)
def test_correlated_noise_matches_stim_statistics(correlated_samples, channel: str) -> None:
    """Exclusive alternatives keep their Stim probabilities: marginal flip rates, every joint flip
    pattern's rate, and the patterns Stim never produces (alternatives firing together) agree."""
    sampled, expected = (samples[channel] for samples in correlated_samples)
    assert_rates_match(sampled, expected, f"{channel} flip rates")
    sampled_patterns, expected_patterns = flip_patterns(sampled), flip_patterns(expected)
    assert_rates_match(sampled_patterns, expected_patterns, f"{channel} joint flip patterns")
    impossible = ~expected_patterns.any(axis=0)
    assert not sampled_patterns[:, impossible].any(), f"{channel} fired exclusive alternatives together"


@pytest.mark.parametrize("name", ["samples.b8", "samples.b8.gz"])
def test_samples_do_not_depend_on_the_thread_count(tmp_path: Path, name: str) -> None:
    jit_path, _ = compile_program(tmp_path, 0.05)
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


def runtime_shots(path: Path, jit_path: str, num_measurements: int, **options) -> list:
    """The shots ``deq_runtime.sample_jit`` writes with ``options``, packed like ``ShotSample`` outcomes."""
    deq_runtime.sample_jit(jit_path, path, **options)
    rows = stim.read_shot_data_file(path=str(path), format="b8", num_measurements=num_measurements)
    return [pack_bits(row.tolist()) for row in rows]


def test_jit_sampler_batches_match_the_runtime_samples_of_successive_seeds(tmp_path: Path) -> None:
    jit_path, circuit = compile_program(tmp_path, 0.05)
    count = circuit.num_measurements
    sampler = JitCompiledSampler(jit_path, 5)
    for batch, seed in enumerate((5, 6)):
        expected = runtime_shots(tmp_path / f"{seed}.b8", jit_path, count, seed=seed, shots=20)
        shots = sampler.sample(20)
        assert [shot.outcomes for shot in shots] == expected
        assert [shot.shot for shot in shots] == list(range(20 * batch, 20 * batch + 20))
        assert not any(shot.HasField("loss_mask") for shot in shots)
    assert sampler.sample(0) == []


def test_jit_sampler_matches_deprecated_fast_dem_cli_output(tmp_path: Path) -> None:
    jit_path, _ = compile_program(tmp_path, 0.05)
    printed = run_sample_cli(jit_path, "--fast-dem", "--seed", 5, "--shots", 20).split()
    assert printed == ["0x" + shot.outcomes.data.hex() for shot in JitCompiledSampler(jit_path, 5).sample(20)]


COIN_FLIPS = """GADGET Coins {
R 0 1 2 3 4 5 6 7
MX 0 1 2 3 4 5 6 7
READOUT rec[-1]
}
PROGRAM CoinFlips {
Coins ()
}"""


def test_jit_sampler_fixed_gauge_zeroes_free_measurements(tmp_path: Path) -> None:
    jit_path, _ = compile_source(tmp_path, COIN_FLIPS, "CoinFlips")
    random_gauge = JitCompiledSampler(jit_path, 8).sample(20)
    fixed_gauge = JitCompiledSampler(jit_path, 8, fixed_gauge=True).sample(20)
    assert {shot.outcomes.size for shot in random_gauge + fixed_gauge} == {8}
    assert any(shot.outcomes.data != b"\x00" for shot in random_gauge)
    assert all(shot.outcomes.data == b"\x00" for shot in fixed_gauge)


def test_jit_sampler_threads_do_not_change_the_samples(tmp_path: Path) -> None:
    jit_path, circuit = compile_program(tmp_path, 0.05)
    count = circuit.num_measurements
    expected = runtime_shots(tmp_path / "reference.b8", jit_path, count, seed=8, shots=20)
    for threads in (0, 1, 3):
        sampler = JitCompiledSampler(jit_path, 8, threads=threads)
        assert [shot.outcomes for shot in sampler.sample(20)] == expected

    sampler = JitCompiledSampler(Path(jit_path), 8, threads=2)
    output = tmp_path / "samples.b8.gz"
    summary = sampler.sample_to_file(output, 20)
    assert summary["seed"] == 8
    assert summary["shots"] == 20
    assert summary["measurements_per_shot"] == count
    assert gzip.decompress(output.read_bytes()) == (tmp_path / "reference.b8").read_bytes()


@pytest.mark.parametrize(("seed", "next_seed"), [(0, 1), (2**64 - 1, 0)])
def test_jit_sampler_batch_seeds_wrap_around(tmp_path: Path, seed: int, next_seed: int) -> None:
    jit_path, _ = compile_program(tmp_path, 0)
    sampler = JitCompiledSampler(jit_path, seed)
    seeds = [sampler.sample_to_file(tmp_path / f"{batch}.b8", 1)["seed"] for batch in range(2)]
    assert seeds == [seed, next_seed]


def test_jit_sampler_without_a_seed_draws_fresh_batches(tmp_path: Path) -> None:
    jit_path, _ = compile_program(tmp_path, 0)
    sampler = JitCompiledSampler(jit_path, None)
    seeds = {sampler.sample_to_file(tmp_path / f"{batch}.b8", 1)["seed"] for batch in range(2)}
    assert len(seeds) == 2


@pytest.mark.parametrize("seed", [-1, 2**64])
def test_jit_sampler_rejects_seeds_outside_the_runtime_range(seed: int) -> None:
    with pytest.raises(ValueError, match=r"between 0 and 2\*\*64 - 1"):
        JitCompiledSampler("circuit.deq.jit", seed)


def run_sample_cli(*arguments: object) -> str:
    return run_sample_process(*arguments).stdout


def run_sample_process(*arguments: object) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "deq", "sample", *map(str, arguments)],
        check=True,
        capture_output=True,
        text=True,
    )


def parse_hex_rows(printed: str, num_measurements: int) -> np.ndarray:
    return np.array([parse_bits(row, num_measurements) for row in printed.split()], dtype=bool)


def test_jit_simulator_cli_streams_gzip_library_to_b8_and_hex(tmp_path: Path) -> None:
    jit_path, circuit = compile_program(tmp_path, 0.05)
    compressed = tmp_path / "circuit.deq.jit.gz"
    compressed.write_bytes(gzip.compress(Path(jit_path).read_bytes()))
    reference = tmp_path / "reference.b8"
    deq_runtime.sample_jit(jit_path, reference, seed=5, shots=100)

    output = tmp_path / "cli.b8"
    summary = json.loads(run_sample_cli(compressed, "--simulator", "jit", "--b8", output, "--seed", 5, "--shots", 100))
    assert summary["shots"] == 100
    assert output.read_bytes() == reference.read_bytes()

    printed = run_sample_cli(compressed, "--simulator", "jit", "--seed", 5, "--shots", 100)
    expected = stim.read_shot_data_file(
        path=str(reference), format="b8", num_measurements=circuit.num_measurements
    )
    assert np.array_equal(parse_hex_rows(printed, circuit.num_measurements), expected)


def test_jit_simulator_cli_writes_compressed_fixed_gauge_samples(tmp_path: Path) -> None:
    jit_path, _ = compile_program(tmp_path, 0.05)
    reference = tmp_path / "reference.b8"
    deq_runtime.sample_jit(jit_path, reference, seed=5, shots=100, fixed_gauge=True)
    output = tmp_path / "cli.b8.gz"
    run_sample_cli(jit_path, "--simulator", "jit", "--fixed-gauge", "--b8", output, "--seed", 5, "--shots", 100)
    assert gzip.decompress(output.read_bytes()) == reference.read_bytes()


@pytest.mark.parametrize("output_options", [(), ("--b8", "{output}")])
def test_deprecated_fast_dem_flag_samples_like_the_jit_simulator(tmp_path: Path, output_options) -> None:
    jit_path, _ = compile_program(tmp_path, 0.05)
    results = {}
    for name, flags in {
        "jit": ("--simulator", "jit"),
        "alias": ("--fast-dem",),
        "both": ("--fast-dem", "--simulator", "jit"),
    }.items():
        output = tmp_path / f"{name}.b8"
        options = [option.format(output=output) for option in output_options]
        completed = run_sample_process(jit_path, *flags, *options, "--seed", 3, "--shots", 20)
        written = output.read_bytes() if options else None
        results[name] = (completed.stdout, written)
        deprecated = "--fast-dem is deprecated; use --simulator jit" in completed.stderr
        assert deprecated == (name != "jit"), completed.stderr
    assert results["jit"] == results["alias"] == results["both"]


def test_jit_simulator_cli_compiles_deq_input(tmp_path: Path) -> None:
    _, circuit = compile_program(tmp_path, 0)
    output = tmp_path / "samples.b8"
    run_sample_cli(
        tmp_path / "circuit.deq", "--program", "MemoryExperiment", "--simulator", "jit",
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


def test_jit_and_qdk_b8_do_not_require_python_stim(tmp_path: Path) -> None:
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
records = sample(sys.argv[1], simulator="jit", shots=2, seed=3, jobs=1)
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
        (("circuit.deq.jit.gz",), {}, "sample it with --simulator jit"),
        (("circuit.deq.jit",), {"simulator": "jit", "noiseless": True}, "--noiseless cannot .* --simulator jit"),
        (("circuit.deq.jit",), {"simulator": "jit", "bin_": "circuit.deq.bin"}, "--bin cannot .* --simulator jit"),
        (("circuit.stim",), {"fixed_gauge": True}, "--fixed-gauge requires --simulator jit"),
        (("circuit.stim",), {"simulator": "stim", "fixed_gauge": True}, "--fixed-gauge requires --simulator jit"),
        (("circuit.stim",), {"simulator": "jit"}, "not .stim"),
        (("circuit.stim",), {"fast_dem": True}, "not .stim"),
        (("circuit.deq.jit",), {"fast_dem": True, "simulator": "qdk"}, "cannot be combined with --simulator qdk"),
        (("circuit.deq.jit",), {"fast_dem": True, "simulator": "stim"}, "cannot be combined with --simulator stim"),
        (("circuit.deq.jit",), {"simulator": "jit", "program": "Main"}, "embeds its program"),
        (("circuit.deq",), {"simulator": "jit"}, "--program is required"),
        (("circuit.stim",), {"interpret": True, "b8": "out.b8"}, "--interpret cannot"),
        (("circuit.deq.jit",), {"fast_dem": True, "loss_b8": "loss.b8"}, "--loss-b8 requires"),
        (("circuit.stim",), {"b8": "out.b8", "loss_b8": "loss.b8"}, "--loss-b8 requires"),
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


@pytest.mark.parametrize("probability", [0, 0.05])
def test_fast_dem_ler_evaluates_readout_only_assertions(tmp_path: Path, capsys, probability: float) -> None:
    compile_program(tmp_path, probability, timed=True)
    simulate__ler(
        str(tmp_path / "circuit.deq"), program="MemoryExperiment", fast_dem=True, decoder="naive",
        shots=40, errors=100, batch_size=40, jobs=1, seed=4, loss_model="none",
    )
    captured = capsys.readouterr()
    assert "deprecated" not in captured.err
    printed = captured.out
    shots = re.search(r"Shots:\s+(\d+)", printed)
    errors = re.search(r"Logical errors:\s+(\d+)", printed)
    assert shots and errors, printed
    assert int(shots.group(1)) == 40
    assert (int(errors.group(1)) > 0) == (probability > 0)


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


def _compile_loss_midswap(tmp_path: Path, p_loss: float, *, d: int = 3, rounds: int = 3, p: float = 0.001) -> Path:
    from deq.cli.jit import transpile

    template = Path(__file__).resolve().parents[1] / "circuit" / "surface_code" / "mid_swap_surface_code.deq"
    raw = template.read_text(encoding="utf-8")
    untimed = (
        "PROGRAM MidSwapMemory {\n"
        "    PrepareZ 0\n"
        "    REPEAT ${rounds - 1} {\n"
        "        MidSwapSyndrome 0\n"
        "    }\n"
        "    MeasureZ 0\n"
        "    ASSERT_EQ rec[-1] 0\n"
        "}"
    )
    timed = (
        "PROGRAM MidSwapMemory {\n"
        "    @START(at=0.0, duration=0.001)\n"
        "    PrepareZ 0\n"
        "% for r in range(rounds - 1):\n"
        '    @START(at=${f"{(r + 1) * 0.001:.6f}"}, duration=0.001)\n'
        "    MidSwapSyndrome 0\n"
        "% endfor\n"
        '    @START(at=${f"{rounds * 0.001:.6f}"}, duration=0.001)\n'
        "    MeasureZ 0\n"
        "    ASSERT_EQ rec[-1] 0\n"
        "}"
    )
    assert untimed in raw
    deq_path = tmp_path / "midswap.deq"
    deq_path.write_text(raw.replace(untimed, timed), encoding="utf-8")
    jit_path = tmp_path / "midswap.deq.jit"
    transpile(
        str(deq_path),
        out=str(jit_path),
        program="MidSwapMemory",
        jobs=1,
        mako=[f"d={d}", f"rounds={rounds}", f"p={p}", f"p_loss={p_loss}", "layout=windowed"],
        skip_mako_warning=True,
        loss_model="neutral-atom",
    )
    return jit_path


def test_fast_dem_loss_propagation_placeholder_and_thread_determinism(tmp_path: Path) -> None:
    from deq.cli.jit import transpile

    # With p_loss=1.0 on a persistent-loss repetition code (replenish=0), every
    # data and ancilla qubit is lost and carries across ports into MeasureZ.
    template = (
        Path(__file__).resolve().parents[2]
        / "documents" / "tutorial" / "examples" / "loss-simulation" / "repetition_code.deq"
    )
    jit_path = tmp_path / "rep_loss.deq.jit"
    transpile(
        str(template),
        out=str(jit_path),
        program="Memory",
        jobs=1,
        mako=["d=3", "p=0.0", "p_loss=1.0", "rounds=2", "replenish=0"],
        skip_mako_warning=True,
        loss_model="neutral-atom",
    )
    s1, l1 = tmp_path / "s1.b8", tmp_path / "l1.b8"
    s4, l4 = tmp_path / "s4.b8.gz", tmp_path / "l4.b8.gz"
    summ1 = deq_runtime.sample_jit(jit_path, s1, seed=7, shots=8, threads=1, loss_output=l1)
    summ4 = deq_runtime.sample_jit(jit_path, s4, seed=7, shots=8, threads=4, loss_output=l4)

    assert summ1["losses"] > 0
    # 2 Syndrome rounds * 2 ancillas + 3 final MeasureZ data measurements = 7 measurements/shot, all lost.
    assert summ1["measurements_per_shot"] == 7
    assert summ1["loss_measurements"] == 7 * 8
    assert summ4["losses"] == summ1["losses"]
    assert summ4["loss_measurements"] == summ1["loss_measurements"]
    assert gzip.decompress(s4.read_bytes()) == s1.read_bytes()
    assert gzip.decompress(l4.read_bytes()) == l1.read_bytes()

    meas = stim.read_shot_data_file(path=str(s1), format="b8", num_measurements=7)
    mask = stim.read_shot_data_file(path=str(l1), format="b8", num_measurements=7)
    assert mask.all()
    assert not meas[mask].any(), "heralded lost measurements must emit 0 placeholder bits"


def test_jit_loss_fixed_gauge_and_cli_loss_b8(tmp_path: Path) -> None:
    jit_path = _compile_loss_midswap(tmp_path, p_loss=0.05)
    s_free, l_free = tmp_path / "free.b8", tmp_path / "free.loss.b8"
    s_fix, l_fix = tmp_path / "fix.b8", tmp_path / "fix.loss.b8"
    summ_free = json.loads(
        run_sample_cli(jit_path, "--simulator", "jit", "--b8", s_free, "--loss-b8", l_free, "--seed", 11, "--shots", 64, "--jobs", 2)
    )
    summ_fix = json.loads(
        run_sample_cli(
            jit_path, "--simulator", "jit", "--fixed-gauge", "--b8", s_fix, "--loss-b8", l_fix, "--seed", 11, "--shots", 64, "--jobs", 2
        )
    )
    assert summ_free["losses"] > 0
    assert summ_free["loss_measurements"] > 0
    assert summ_fix["losses"] == summ_free["losses"]
    assert summ_fix["loss_measurements"] == summ_free["loss_measurements"]
    assert l_fix.read_bytes() == l_free.read_bytes()

    meas = stim.read_shot_data_file(path=str(s_free), format="b8", num_measurements=summ_free["measurements_per_shot"])
    mask = stim.read_shot_data_file(path=str(l_free), format="b8", num_measurements=summ_free["measurements_per_shot"])
    assert not meas[mask].any()


def test_jit_samplers_report_which_measurements_were_lost(tmp_path: Path) -> None:
    source = """GADGET G { R 0 1  X 0 1  LOSS_ERROR(0.5) 0  M 0 1 }
    PROGRAM Main { G }"""
    jit_path = _compile_inline_loss_program(tmp_path, "single_loss", source)
    count = 2
    mask_path = tmp_path / "loss.b8"
    expected = runtime_shots(tmp_path / "s.b8", str(jit_path), count, seed=3, shots=64, loss_output=mask_path)
    masks = stim.read_shot_data_file(path=str(mask_path), format="b8", num_measurements=count)
    assert {tuple(row) for row in masks.tolist()} == {(False, False), (True, False)}

    shots = JitCompiledSampler(jit_path, 3).sample(64)
    assert [shot.outcomes for shot in shots] == expected
    assert [shot.HasField("loss_mask") for shot in shots] == masks.any(axis=1).tolist()
    assert all(shot.loss_mask == pack_bits([True, False]) for shot in shots if shot.HasField("loss_mask"))

    session = deq_runtime.JitSamplerSession(jit_path, seed=3)
    seen = set()
    for seed in range(64):
        session.restart(seed=seed)
        gadget = session.apply("G")
        seen.add((gadget.measurements, gadget.loss_mask))
    assert seen == {(b"\x03", b"\x00"), (b"\x02", b"\x01")}

    lossless = _compile_inline_loss_program(tmp_path, "lossless", source.replace("LOSS_ERROR(0.5) 0", ""))
    session = deq_runtime.JitSamplerSession(lossless, seed=3)
    gadget = session.apply("G")
    assert (gadget.measurements, gadget.loss_mask) == (b"\x03", b"\x00")


def test_a_loss_mask_may_have_bytes_without_loss(tmp_path: Path) -> None:
    source = "GADGET G { R 0 1  LOSS_ERROR(1) 1  M 0 0 0 0 0 0 0 0 1 } PROGRAM Main { G }"
    [shot] = JitCompiledSampler(_compile_inline_loss_program(tmp_path, "last", source), 3).sample(1)
    assert shot.loss_mask == pack_bits([False] * 8 + [True])


@pytest.mark.parametrize("compressed", [False, True])
def test_b8_without_a_loss_mask_is_rejected_before_sampling(tmp_path: Path, compressed: bool) -> None:
    """Whether a run is accepted must not depend on the losses that its shots happen to have."""
    source = """GADGET Lossy { R 0  LOSS_ERROR(1e-9) 0  M 0 }
    GADGET Clean { R 0  LOSS_ERROR(0) 0  M 0 }
    PROGRAM WithLoss { Clean Lossy }
    PROGRAM WithoutLoss { REPEAT 200 { Clean } }"""
    for program, is_rejected in (("WithLoss", True), ("WithoutLoss", False)):
        jit_path = _compile_inline_loss_program(tmp_path, program, source, program)
        if compressed:
            Path(f"{jit_path}.gz").write_bytes(gzip.compress(jit_path.read_bytes()))
            jit_path = Path(f"{jit_path}.gz")
        output = tmp_path / f"{program}.b8"
        for sample in (
            lambda: sample_cli.sample(str(jit_path), simulator="jit", b8=str(output), shots=1, seed=3),
            lambda: JitCompiledSampler(jit_path, 3).sample_to_file(output, 1),
            lambda: deq_runtime.sample_jit(jit_path, output, seed=3),
        ):
            output.unlink(missing_ok=True)
            if is_rejected:
                with pytest.raises(ValueError, match="gadget Lossy can lose qubits.*--loss-b8"):
                    sample()
            else:
                sample()
            assert output.exists() != is_rejected


def test_a_session_measures_what_the_assumed_readouts_say(tmp_path: Path) -> None:
    source = """CODE Bare [[1,1]] { LOGICAL X0 Z0 }
    GADGET Prepare { R 0  OUTPUT Bare 0 }
    GADGET Read { INPUT Bare 0  M 0  READOUT rec[-1] }
    PROGRAM Main { Prepare 0  Read 0 }"""
    session = deq_runtime.JitSamplerSession(_compile_inline_loss_program(tmp_path, "bare", source), seed=3)
    seen = set()
    for assumed in (None, False, True):
        for _ in range(64):
            prepared = session.apply("Prepare")
            assert prepared.readouts == []
            read = session.apply("Read", [(prepared.gid, 0)], readouts=[assumed])
            assert (read.measurement_count, read.readouts) == (1, [read.measurements == b"\x01"])
            seen.add((assumed, read.measurements))
    assert seen == {(None, b"\x00"), (None, b"\x01"), (False, b"\x00"), (True, b"\x01")}
    prepared = session.apply("Prepare")
    with pytest.raises(ValueError, match="2 assumed values for a gadget with 1 logical readouts"):
        session.apply("Read", [(prepared.gid, 0)], readouts=[None, None])


def test_a_readout_that_the_checks_determine_has_its_noiseless_value(tmp_path: Path) -> None:
    source = "GADGET G { R 0  X_ERROR(0.5) 0  M 0  READOUT rec[-1] } PROGRAM Main { G }"
    session = deq_runtime.JitSamplerSession(compile_source(tmp_path, source, "Main")[0])
    seen = set()
    for seed in range(100):
        session.restart(seed=seed)
        gadget = session.apply("G")
        assert gadget.readouts == [False]
        seen.add(gadget.measurements)
    assert seen == {b"\x00", b"\x01"}


def test_a_session_may_be_used_from_another_thread(tmp_path: Path) -> None:
    source = "GADGET G { R 0  X 0  M 0 } PROGRAM Main { G }"
    session = deq_runtime.JitSamplerSession(compile_source(tmp_path, source, "Main")[0], seed=1)
    with ThreadPoolExecutor(1) as pool:
        gadget = pool.submit(session.apply, "G").result()
    assert repr(gadget) == "AppliedGadget(gid=1, measurements=b'\\x01', readouts=\"\", attempts=1)"
    assert session.apply("G").gid == 2


def test_other_threads_run_during_repeated_attempts(tmp_path: Path) -> None:
    source = "GADGET G { R 0  X_ERROR(1) 0  M 0 } PROGRAM Main { G }"
    session = deq_runtime.JitSamplerSession(compile_source(tmp_path, source, "Main")[0], seed=1)
    with ThreadPoolExecutor(1) as pool:
        attempts = pool.submit(session.apply, "G", max_attempts=10**7)
        longest, last = 0.0, time.perf_counter()
        while not attempts.done():
            time.sleep(0.001)
            longest, last = max(longest, time.perf_counter() - last), time.perf_counter()
        with pytest.raises(ValueError, match="failed in each"):
            attempts.result()
    assert longest < 0.2


def test_a_busy_thread_hardly_slows_down_repeated_attempts(tmp_path: Path) -> None:
    source = "GADGET G { R 0  X_ERROR(1) 0  M 0 } PROGRAM Main { G }"
    session = deq_runtime.JitSamplerSession(compile_source(tmp_path, source, "Main")[0], seed=1)

    def attempt() -> float:
        start = time.perf_counter()
        with pytest.raises(ValueError, match="failed in each"):
            session.apply("G", max_attempts=2 * 10**6)
        return time.perf_counter() - start

    alone = min(attempt() for _ in range(3))
    stop = threading.Event()

    def keep_busy() -> None:
        while not stop.is_set():
            pass

    with ThreadPoolExecutor(1) as pool:
        pool.submit(keep_busy)
        try:
            beside = min(attempt() for _ in range(3))
        finally:
            stop.set()
    assert beside < 4 * alone + 0.05


@pytest.mark.skipif(sys.platform == "win32", reason="needs setitimer")
def test_hopeless_attempts_can_be_interrupted(tmp_path: Path) -> None:
    source = "GADGET G { R 0  X_ERROR(1) 0  M 0 } PROGRAM Main { G }"
    session = deq_runtime.JitSamplerSession(compile_source(tmp_path, source, "Main")[0], seed=1)

    def interrupt(*_: object) -> None:
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGALRM, interrupt)
    try:
        signal.setitimer(signal.ITIMER_REAL, 0.2)
        with pytest.raises(KeyboardInterrupt):
            session.apply("G", max_attempts=2**62)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
    with pytest.raises(ValueError, match="failed in each of 3 attempts"):
        session.apply("G", max_attempts=3)


def test_simulate_timing_decodes_lost_measurements_as_lost(tmp_path: Path, capsys) -> None:
    # Every lost measurement of this code reads 0, where the right outcome is 1.
    source = """CODE Rep [[3,1,1]] { LOGICAL X0*X1*X2 Z0 STABILIZER Z0*Z1 Z1*Z2 }
    GADGET Prepare { R 0 1 2  X_ERROR(0.001) 0 1 2  OUTPUT Rep 0 1 2 }
    GADGET Measure { INPUT Rep 0 1 2  X 0 1 2  LOSS_ERROR(0.2) 0 1 2  M 0 1 2  READOUT rec[-3] }
    PROGRAM Main {
        @START(at=0.0, duration=0.001) Prepare 0
        @START(at=0.001, duration=0.001) Measure 0
        ASSERT_EQ rec[-1] 1
    }"""
    jit_path = _compile_inline_loss_program(tmp_path, "repetition", source)
    samples, mask = tmp_path / "samples.b8", tmp_path / "loss.b8"
    deq_runtime.sample_jit(jit_path, samples, seed=1, shots=2000, loss_output=mask)

    def logical_errors(loss_b8: Path) -> int:
        simulate__timing(
            str(jit_path), str(samples), loss_b8=str(loss_b8), coordinator="monolithic", untimed=True
        )
        [errors] = re.findall(r"Logical errors:\s+(\d+)", capsys.readouterr().out)
        return int(errors)

    unaware = tmp_path / "unaware.b8"
    unaware.write_bytes(bytes(2000))
    # About 0.2**2 * 3 of the shots lose two measurements, which reads like an error of the third.
    assert logical_errors(unaware) > 100
    assert logical_errors(mask) < 40
    short = tmp_path / "short.b8"
    short.write_bytes(samples.read_bytes()[:1000])
    other = tmp_path / "other.b8"
    deq_runtime.sample_jit(jit_path, tmp_path / "other_samples.b8", seed=2, shots=2000, loss_output=other)
    for files, message in [((short, mask), "samples ended before the mask"), ((samples, other), "reads 1")]:
        with pytest.raises(RuntimeError, match=message):
            simulate__timing(
                str(jit_path), str(files[0]), loss_b8=str(files[1]), coordinator="monolithic", untimed=True
            )
    with pytest.raises(RuntimeError, match="gadget Measure can lose qubits.*--loss-b8"):
        simulate__timing(str(jit_path), str(samples), coordinator="monolithic", untimed=True)


@pytest.mark.parametrize("coordinator", ["monolithic", "window"])
def test_lost_measurements_get_independent_reproducible_bits_in_every_shot(
    tmp_path: Path, capsys, coordinator: str
) -> None:
    import deq.proto.simulator_pb2 as simulator_pb

    # All qubits are lost, and nothing corrects the readouts: they are the bits that replace the measurements.
    source = """GADGET G { R 0 1  LOSS_ERROR(1) 0 1  M 0 1  READOUT rec[-1]  READOUT rec[-2] }
    PROGRAM Main {
        @START(at=0.0, duration=0.001) G
        @START(at=0.001, duration=0.001) G
        ASSERT_EQ rec[-1] 0
    }"""
    jit_path = _compile_inline_loss_program(tmp_path, "lost", source)
    config = {"loss_strategy": "ignore"}
    trace_path = tmp_path / "trace.pb"

    def simulate(seed: int | None, batch_size: int, jobs: int, *, shots: int = 400, **options: object) -> np.ndarray:
        simulate__ler(
            str(tmp_path / "lost.deq"), program="Main", fast_dem=True, decoder="naive", coordinator=coordinator,
            coordinator_config=json.dumps(config), shots=shots, errors=10**6, batch_size=batch_size, jobs=jobs,
            seed=seed, simulator_trace_output=str(trace_path), **options,
        )
        trace = simulator_pb.SimulatorTrace.FromString(trace_path.read_bytes())
        readouts = [shot.decode_result.readouts for shot in trace.shots]
        assert all(bits.size == 4 for bits in readouts)
        return np.array([[bits.data[0] >> (7 - index) & 1 for index in range(4)] for bits in readouts])

    bits = simulate(5, 400, 1)
    for batch_size, jobs, simulator in [(150, 3, "static"), (200, 2, "jit-static")]:
        np.testing.assert_array_equal(simulate(5, batch_size, jobs, simulator=simulator), bits)
    np.testing.assert_array_equal(simulate(5, 100, 1, shots=100), bits[:100])
    # Each pair of columns is independent, and so are consecutive shots, batches of 150, and another seed.
    columns = np.hstack([bits[150:], bits[149:-1], bits[:-150], simulate(6, 250, 1, shots=250)]) * 2.0 - 1
    correlation = columns.T @ columns / len(columns) - np.eye(columns.shape[1])
    assert np.abs(columns.mean(axis=0)).max() < 0.25 and np.abs(correlation).max() < 0.27

    # Without a seed, each run draws one for everything, and prints it.
    capsys.readouterr()
    unseeded = simulate(None, 150, 2)
    seed = int(re.search(r"seed (\d+)\)", capsys.readouterr().out).group(1))
    assert not np.array_equal(simulate(None, 150, 2), unseeded)
    np.testing.assert_array_equal(simulate(seed, 150, 2), unseeded)

    # A seed in the configuration holds for every batch.
    config["loss_random_imputation_seed"] = 5
    np.testing.assert_array_equal(simulate(6, 150, 2), bits)
    del config["loss_random_imputation_seed"]

    samples, mask = tmp_path / "samples.b8", tmp_path / "loss.b8"
    deq_runtime.sample_jit(jit_path, samples, seed=1, shots=100, loss_output=mask)
    capsys.readouterr()
    simulate__timing(
        str(jit_path), str(samples), loss_b8=str(mask), seed=5, decoder="naive", coordinator=coordinator,
        coordinator_config=json.dumps(config), untimed=True,
    )
    failed = re.findall(r"failed assertions (\d)/1", capsys.readouterr().out)
    # The assertion reads the last readout.
    assert [int(count) for count in failed] == bits[:100, 3].tolist()


def test_fast_dem_simulate_ler_loss_reweight_beats_ignore(tmp_path: Path) -> None:
    from deq.cli.simulate import simulate__ler

    jit_path = _compile_loss_midswap(tmp_path, p_loss=0.05)
    deq_path = tmp_path / "midswap.deq"
    mako = ["d=3", "rounds=3", "p=0.001", "p_loss=0.05", "layout=windowed"]
    # Run via _run_batch directly through simulate__ler's fast-dem path with save dir to verify end-to-end.
    from deq.cli.jit import compile_program_for_jit
    from deq.compiler.jit_compiler import static_jit_compiler
    from deq.cli.simulate import _run_batch, _rhai_assertion_script
    from deq.circuit.mako_support import parse_mako_vars
    from deq.circuit.parser import render_and_parse_files
    from deqagram import CodeDefinition, ProgramDefinition
    import deq.proto.deq_jit_pb2 as jit_pb

    lib = jit_pb.JitLibrary.FromString(jit_path.read_bytes())
    bin_path = tmp_path / "midswap.deq.bin"
    bin_path.write_bytes(static_jit_compiler(lib).SerializeToString())
    merged = render_and_parse_files([str(deq_path)], mako_defs=parse_mako_vars(mako), skip_mako_warning=True)
    programs = {x.name: x for x in merged.definitions if isinstance(x, ProgramDefinition)}
    codes = {x.name: x for x in merged.definitions if isinstance(x, CodeDefinition)}
    _, assertions = compile_program_for_jit(lib, programs["MidSwapMemory"], programs, codes=codes)
    assert_path = tmp_path / "midswap.rhai"
    assert_path.write_text(_rhai_assertion_script(assertions, programs["MidSwapMemory"]), encoding="utf-8")

    r_reweight = _run_batch(
        bin_path=str(bin_path), stim_path="", jit_path=str(jit_path), batch_size=500, max_errors=500,
        decoder="mwpm", decoder_config=None, coordinator="monolithic",
        coordinator_config=json.dumps({"loss_strategy": "reweight", "loss_random_imputation_seed": 19}),
        seed=19, debug_dir=None, simulator="static", fast_dem_assertions=str(assert_path),
    )
    r_ignore = _run_batch(
        bin_path=str(bin_path), stim_path="", jit_path=str(jit_path), batch_size=500, max_errors=500,
        decoder="mwpm", decoder_config=None, coordinator="monolithic",
        coordinator_config=json.dumps({"loss_strategy": "ignore", "loss_random_imputation_seed": 19}),
        seed=19, debug_dir=None, simulator="static", fast_dem_assertions=str(assert_path),
    )
    assert r_reweight["shots"] == 500 and r_ignore["shots"] == 500
    assert r_reweight["logical_errors"] < r_ignore["logical_errors"]
    assert not list(tmp_path.glob("*.b8")), "the samples of a batch are temporary"


def _compile_inline_loss_program(tmp_path: Path, name: str, source: str, program: str = "Main") -> Path:
    from deq.cli.jit import transpile

    deq_path = tmp_path / f"{name}.deq"
    jit_path = tmp_path / f"{name}.deq.jit"
    deq_path.write_text(source, encoding="utf-8")
    transpile(
        str(deq_path),
        out=str(jit_path),
        program=program,
        jobs=1,
        loss_model="neutral-atom",
    )
    return jit_path


def _sample_outcomes(jit_path: Path, tmp_path: Path, *, tag: str, shots: int, seed: int) -> tuple[dict[str, int], dict[str, int]]:
    from collections import Counter

    out_b8 = tmp_path / f"{tag}.b8"
    loss_b8 = tmp_path / f"{tag}.loss.b8"
    summary = deq_runtime.sample_jit(jit_path, out_b8, seed=seed, shots=shots, threads=2, loss_output=loss_b8)
    n = summary["measurements_per_shot"]
    meas = stim.read_shot_data_file(path=str(out_b8), format="b8", num_measurements=n)
    mask = stim.read_shot_data_file(path=str(loss_b8), format="b8", num_measurements=n)
    assert not meas[mask].any(), "heralded lost measurements must emit 0 placeholder bits"
    counts = Counter(
        "".join("-" if mask[s, i] else ("1" if meas[s, i] else "0") for i in range(n))
        for s in range(shots)
    )
    return dict(counts), summary


def test_fast_dem_correlated_loss_branches_match_marginals(tmp_path: Path) -> None:
    source = """
    GADGET G {
        R 0 1
        CORRELATED_ERROR(0.1) L0
        ELSE_CORRELATED_ERROR(0.1111111111111111) L1
        ELSE_CORRELATED_ERROR(0.125) L0 L1
        M 0 1
    }
    PROGRAM Main {
        G
    }
    """
    jit_path = _compile_inline_loss_program(tmp_path, "corr_loss", source)
    shots = 2000
    counts, _ = _sample_outcomes(jit_path, tmp_path, tag="corr_loss", shots=shots, seed=351)
    assert set(counts) == {"00", "-0", "0-", "--"}
    assert counts["00"] / shots == pytest.approx(0.7, abs=0.03)
    for outcome in ("-0", "0-", "--"):
        assert counts[outcome] / shots == pytest.approx(0.1, abs=0.025)


@pytest.mark.parametrize("use_compose", [False, True])
def test_fast_dem_mixed_correlated_pauli_and_loss_exact_correlation(tmp_path: Path, use_compose: bool) -> None:
    source = """
    GADGET G {
        R 0 1 2
        CORRELATED_ERROR(0.2) X1
        ELSE_CORRELATED_ERROR(0.25) L0
        ELSE_CORRELATED_ERROR(0.3333333333333333) L0 X1 Y2
        M 0 1 2
    }
    COMPOSE C {
        G
    }
    PROGRAM Main {
        G
    }
    PROGRAM Composed {
        C
    }
    """
    program = "Composed" if use_compose else "Main"
    jit_path = _compile_inline_loss_program(tmp_path, f"mixed_{program}", source, program=program)
    shots = 2000
    counts, _ = _sample_outcomes(jit_path, tmp_path, tag=f"mixed_{program}", shots=shots, seed=17)
    # Exact outcomes: no-fault (0.4), pure X1 (0.2), pure L0 (0.2), mixed L0 X1 Y2 (0.2).
    # Any decorrelated outcome like "-10", "-01", or "011" must never appear.
    assert set(counts) == {"000", "010", "-00", "-11"}
    assert counts["000"] / shots == pytest.approx(0.4, abs=0.03)
    for outcome in ("010", "-00", "-11"):
        assert counts[outcome] / shots == pytest.approx(0.2, abs=0.03)


def test_fast_dem_already_lost_qubit_idempotent_with_correlated_pauli_loss(tmp_path: Path) -> None:
    source = """
    GADGET G {
        R 0 1
        LOSS_ERROR(1.0) 0
        CORRELATED_ERROR(0.2) X0
        ELSE_CORRELATED_ERROR(0.25) L0
        ELSE_CORRELATED_ERROR(0.3333333333333333) L0 X1
        M 0 1
    }
    PROGRAM Main {
        G
    }
    """
    jit_path = _compile_inline_loss_program(tmp_path, "already_lost", source)
    shots = 2000
    counts, summary = _sample_outcomes(jit_path, tmp_path, tag="already_lost", shots=shots, seed=29)
    # Qubit 0 is lost once by LOSS_ERROR(1.0) 0 and never freshly lost again by the correlated chain;
    # the L0 X1 branch still flips qubit 1 with probability 0.2.
    assert summary["losses"] == shots
    assert set(counts) == {"-0", "-1"}
    assert counts["-0"] / shots == pytest.approx(0.8, abs=0.03)
    assert counts["-1"] / shots == pytest.approx(0.2, abs=0.03)
