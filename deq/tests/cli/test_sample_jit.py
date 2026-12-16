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


def test_fast_dem_loss_fixed_gauge_and_cli_loss_b8(tmp_path: Path) -> None:
    jit_path = _compile_loss_midswap(tmp_path, p_loss=0.05)
    s_free, l_free = tmp_path / "free.b8", tmp_path / "free.loss.b8"
    s_fix, l_fix = tmp_path / "fix.b8", tmp_path / "fix.loss.b8"
    summ_free = json.loads(
        run_sample_cli(jit_path, "--fast-dem", "--b8", s_free, "--loss-b8", l_free, "--seed", 11, "--shots", 64, "--jobs", 2)
    )
    summ_fix = json.loads(
        run_sample_cli(
            jit_path, "--fast-dem", "--fixed-gauge", "--b8", s_fix, "--loss-b8", l_fix, "--seed", 11, "--shots", 64, "--jobs", 2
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
