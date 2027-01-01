"""Conformance tests for the QDK and optional Stim sampling backends."""

from importlib.util import find_spec
import subprocess
import sys

import pytest
from qdk._native import Result

import deq.cli.sample as sample_cli
from deq.sampler import QdkCompiledSampler, ShotSample
from deq.proto.util_pb2 import BitVector
from deq.sampler.qdk import lower_for_qdk
from deq.cli.util import parse_bits

_SIMULATORS = [
    "qdk",
    pytest.param(
        "stim",
        marks=pytest.mark.skipif(
            find_spec("stim") is None, reason="stim not installed"
        ),
    ),
]


@pytest.mark.parametrize("simulator", _SIMULATORS)
def test_backends_match_deterministic_circuit(simulator: str) -> None:
    samples = sample_cli._sample_stim_text(
        "R 0 1\nX 1\nM 0 1\n", shots=8, seed=17, simulator=simulator
    )
    assert all(parse_bits(sample, 2) == [0, 1] for sample in samples)


@pytest.mark.parametrize("simulator", _SIMULATORS)
def test_backends_produce_balanced_random_measurements(simulator: str) -> None:
    samples = sample_cli._sample_stim_text(
        "H 0\nM 0\n", shots=2_000, seed=23, simulator=simulator
    )
    ones = sum(parse_bits(sample, 1)[0] for sample in samples)
    assert 850 < ones < 1_150


@pytest.mark.parametrize("simulator", _SIMULATORS)
def test_backends_apply_noise_probability(simulator: str) -> None:
    samples = sample_cli._sample_stim_text(
        "R 0\nX_ERROR(0.25) 0\nM 0\n",
        shots=2_000,
        seed=31,
        simulator=simulator,
    )
    ones = sum(parse_bits(sample, 1)[0] for sample in samples)
    assert 400 < ones < 600


@pytest.mark.parametrize("simulator", _SIMULATORS)
def test_backends_preserve_feedback_measurement_order(simulator: str) -> None:
    samples = sample_cli._sample_stim_text(
        "H 0\nM 0\nCX rec[-1] 1\nM 1\n",
        shots=200,
        seed=37,
        simulator=simulator,
    )
    assert all(
        first == second for first, second in map(lambda s: parse_bits(s, 2), samples)
    )


def test_qdk_compiles_once_and_advances_seed(monkeypatch) -> None:
    import qdk.simulation
    import qdk.stim

    compile_calls = 0
    seeds: list[int | None] = []

    def fake_compile(source, noise):
        nonlocal compile_calls
        compile_calls += 1
        assert source == "M 0"
        assert noise is None
        return "qir", "noise"

    def fake_run_qir(qir, *, shots, noise, seed, type):
        assert (qir, noise, type) == ("qir", "noise", "clifford")
        seeds.append(seed)
        return [[Result.Zero] for _ in range(shots)]

    monkeypatch.setattr(qdk.stim, "compile", fake_compile)
    monkeypatch.setattr(qdk.simulation, "run_qir", fake_run_qir)

    sampler = QdkCompiledSampler("M 0", seed=(1 << 32) - 1)
    zero = BitVector(size=1, data=b"\x00")
    assert sampler.sample(2) == [ShotSample(outcomes=zero, shot=shot) for shot in (0, 1)]
    assert sampler.sample(1) == [ShotSample(outcomes=zero, shot=2)]
    assert compile_calls == 1
    assert seeds == [(1 << 32) - 1, 0]


def test_qdk_rejects_measurement_count_mismatch(monkeypatch) -> None:
    import qdk.simulation
    import qdk.stim

    monkeypatch.setattr(qdk.stim, "compile", lambda source, noise: ("qir", "noise"))
    monkeypatch.setattr(
        qdk.simulation,
        "run_qir",
        lambda *args, **kwargs: [[Result.Zero, Result.One]],
    )

    sampler = QdkCompiledSampler("M 0", seed=73)
    with pytest.raises(RuntimeError, match="2 measurements.*declaring 1"):
        sampler.sample(1)


def test_qdk_unknown_result_is_not_coerced_to_a_bit(monkeypatch) -> None:
    import qdk.simulation
    import qdk.stim

    monkeypatch.setattr(qdk.stim, "compile", lambda source, noise: ("qir", "noise"))
    monkeypatch.setattr(qdk.simulation, "run_qir", lambda *args, **kwargs: [["unknown"]])
    with pytest.raises(RuntimeError, match="unknown measurement result"):
        QdkCompiledSampler("M 0", seed=73).sample(1)


def test_qdk_seed_is_reproducible_across_preselection_refills() -> None:
    circuit = "SELECT {\nH 0\nM 0\nREQUIRE rec[-1]\n}\n"
    first = sample_cli._sample_stim_text(circuit, shots=40, seed=29, simulator="qdk")
    second = sample_cli._sample_stim_text(circuit, shots=40, seed=29, simulator="qdk")
    assert first == second
    assert all(parse_bits(sample, 1) == [0] for sample in first)


@pytest.mark.parametrize(
    ("circuit", "bits"),
    [
        ("H 0\nCX 0 1\nMPP X0*X1 Z0*Z1\n", [0, 0]),
        ("R 0 1\nX 0\nMPP Z0*Z1\n", [1]),
        ("R 0 1\nX 0\nMPP !Z0*Z1\n", [0]),
        ("R 0 1\nM(1) 0\nCX rec[-1] 1\nM 1\n", [1, 1]),
    ],
)
def test_qdk_native_deterministic_circuits(circuit: str, bits: list[int]) -> None:
    samples = sample_cli._sample_stim_text(circuit, shots=20, seed=59, simulator="qdk")
    assert all(parse_bits(sample, len(bits)) == bits for sample in samples)


def test_qdk_overlapping_products_preserve_order() -> None:
    samples = sample_cli._sample_stim_text(
        "H 0\nCX 0 1\nCX 1 2\nMPP Z0*Z1 Z1*Z2\n",
        shots=20,
        seed=61,
        simulator="qdk",
    )
    assert all(parse_bits(sample, 2) == [0, 0] for sample in samples)


def test_qdk_product_measurement_preserves_projected_state() -> None:
    samples = sample_cli._sample_stim_text(
        "H 0\nMPP Z0\nM 0\n", shots=200, seed=67, simulator="qdk"
    )
    assert all(
        first == second for first, second in map(lambda s: parse_bits(s, 2), samples)
    )


@pytest.mark.parametrize(
    "circuit",
    [
        "R 0\nM(0.25) 0\n",
        "H 0 1\nMPP(0.25) X0*X1\n",
        "H 0 1\nMPP[test](0.25) X0*X1\n",
    ],
)
def test_qdk_native_noisy_measurements(circuit: str) -> None:
    samples = sample_cli._sample_stim_text(
        circuit, shots=2_000, seed=79, simulator="qdk"
    )
    ones = sum(parse_bits(sample, 1)[0] for sample in samples)
    assert 400 < ones < 600


@pytest.mark.parametrize(("rotation", "inverse"), [("SPP", "S_DAG"), ("SPP_DAG", "S")])
def test_qdk_native_pauli_product_rotation(rotation: str, inverse: str) -> None:
    samples = sample_cli._sample_stim_text(
        f"H 0\n{rotation} Z0\n{inverse} 0\nH 0\nM 0\n",
        shots=100,
        seed=53,
        simulator="qdk",
    )
    assert all(parse_bits(sample, 1) == [0] for sample in samples)


@pytest.mark.parametrize(
    "circuit",
    [
        "M(0.25) 0",
        "MPP[test](0.25) X0*X1",
        "SPP X0*Y1",
        "SPP_DAG X0*Y1",
        "M[tag with spaces] 0",
        "M[tag{#inside] 0 # outside",
    ],
)
def test_qdk_1_32_native_instructions_are_not_lowered(circuit: str) -> None:
    assert lower_for_qdk(circuit) == circuit


def test_qdk_1_32_mpad_is_lowered_to_real_measurements() -> None:
    lowered = lower_for_qdk("MPAD 0 1")
    assert "MPAD" not in lowered
    assert lowered.count("M ") == 2


@pytest.mark.parametrize(
    "source,expected",
    [
        ("R 0\nM[tag with spaces] 0", [0]),
        ("R 0\nM[tag{#inside] 0 # outside", [0]),
        ("MPAD[tag with spaces#inside] 0 1 # outside", [0, 1]),
        ("R 0\nHERALDED_PAULI_CHANNEL_1(0, 1, 0, 0) 0\nM 0", [1, 1]),
    ],
)
def test_qdk_sampling_preserves_valid_instruction_head_spacing(source, expected):
    samples = sample_cli._sample_stim_text(source, shots=2, seed=3)
    assert [parse_bits(sample, len(expected)) for sample in samples] == [expected] * 2


@pytest.mark.parametrize(
    "line",
    [
        "M 0 1",
        "  m(0.25) 0",
        "MPAD[tag with spaces#inside] 0 1 # outside",
        "HERALDED_PAULI_CHANNEL_1(0, 1, 0, 0) 0",
        "REPEAT[round #1] 2 {",
        "MPP X0*X1 Z2",
        "}",
        "# comment",
        "",
    ],
)
def test_qdk_adapter_splits_instructions_like_the_transpiler(line):
    """The embedded QDK adapter cannot import deq, so it carries its own copy
    of the instruction pattern; both must split lines identically."""
    import deq_runtime
    from deq.transpiler.circuits.metadata import split_stim_instruction

    adapter = deq_runtime.builtin_sampler("qdk_sampler")
    expected = split_stim_instruction(line)
    assert adapter._split_instruction(line) == (
        None if expected is None else tuple(expected)
    )


def test_padding_scratch_allocation_ignores_repeat_counts():
    lowered = lower_for_qdk("REPEAT 1000 {\nMPAD 0 1\n}")
    assert lowered == "REPEAT 1000 {\nR 0\nM 0\nR 0\nM !0\n}"


def test_qdk_sampler_counts_tagged_repeats():
    sampler = QdkCompiledSampler("REPEAT[round #1] 2 {\nM[tag#inside] 0\n}", seed=3)
    shot = sampler.sample(1)[0]
    assert shot.outcomes.size == 2
    assert shot.outcomes.data == b"\x00"


def test_qdk_lowers_heralded_pauli_channel() -> None:
    samples = sample_cli._sample_stim_text(
        "R 0\nHERALDED_PAULI_CHANNEL_1(0,1,0,0) 0\nM 0\n",
        shots=20,
        seed=83,
        simulator="qdk",
    )
    assert all(parse_bits(sample, 2) == [1, 1] for sample in samples)


def test_qdk_lowers_normalized_heralded_channel_without_roundoff_error() -> None:
    sampler = QdkCompiledSampler(
        "HERALDED_PAULI_CHANNEL_1(0.1,0.2,0.3,0.4) 0", seed=87
    )
    assert len(sampler.sample(2)) == 2


def test_qdk_lowers_heralded_erase() -> None:
    samples = sample_cli._sample_stim_text(
        "R 0\nHERALDED_ERASE(1) 0\nM 0\n",
        shots=2_000,
        seed=89,
        simulator="qdk",
    )
    measurements = [parse_bits(sample, 2) for sample in samples]
    assert all(herald == 1 for herald, _ in measurements)
    assert 850 < sum(data for _, data in measurements) < 1_150


def test_qdk_unknown_gate_suggests_stim_backend() -> None:
    with pytest.raises(ValueError, match="--simulator stim"):
        sample_cli._sample_stim_text("NOT_A_GATE 0\n", shots=1, seed=3, simulator="qdk")


@pytest.mark.parametrize(
    "instruction",
    [
        "H",
        "CX",
        "MPP",
        "M(0.1)",
        "MPAD",
        "MPAD(0.1)",
        "HERALDED_ERASE(0.1)",
        "HERALDED_PAULI_CHANNEL_1(0.1,0.2,0.3,0.4)",
    ],
)
def test_qdk_targetless_instructions_are_noops(instruction: str) -> None:
    empty = BitVector(size=0, data=b"")
    assert [shot.outcomes for shot in QdkCompiledSampler(instruction, seed=3).sample(2)] == [empty, empty]
    circuit = f"R 0 1\nX 0\nM 0\n{instruction}\nCX rec[-1] 1\nM 1"
    expected = BitVector(size=2, data=b"\xc0")
    assert [shot.outcomes for shot in QdkCompiledSampler(circuit, seed=3).sample(2)] == [expected, expected]


@pytest.mark.parametrize(
    "instruction",
    ["MPAD(-0.1)", "MPAD(1.1)", "MPAD(nan)", "HERALDED_ERASE(nan)"],
)
def test_qdk_targetless_workarounds_reject_invalid_probabilities(
    instruction: str,
) -> None:
    with pytest.raises(ValueError, match="probabilit.*must be between 0 and 1"):
        QdkCompiledSampler(instruction, seed=3)


def test_qdk_loss_result_has_a_separate_mask() -> None:
    assert sample_cli._sample_stim_text(
        "R 0\nLOSS_ERROR(1) 0\nM 0\n", shots=1, seed=3, simulator="qdk"
    ) == ["0x00 0x80"]


def test_unknown_simulator_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown simulator"):
        sample_cli._sample_stim_text("M 0\n", shots=1, seed=3, simulator="unknown")


@pytest.mark.parametrize("simulator", _SIMULATORS)
def test_cli_accepts_explicit_simulator(tmp_path, simulator: str) -> None:
    stim_file = tmp_path / "deterministic.stim"
    stim_file.write_text("R 0\nX 0\nM 0\n", encoding="utf-8")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "deq",
            "sample",
            str(stim_file),
            "--simulator",
            simulator,
            "--shots",
            "2",
            "--seed",
            "41",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert [parse_bits(sample, 1) for sample in result.stdout.splitlines()] == [
        [1],
        [1],
    ]
