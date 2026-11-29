"""Fixed-gauge and compressed fast-DEM samples of a 3aux lattice-surgery brickwall."""

import gzip
import sys
from pathlib import Path

import numpy as np
import pytest
import stim

deq_runtime = pytest.importorskip("deq_runtime")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "jit-basics"))

from deq.circuit.parser import parse_file  # noqa: E402
from deq.cli.jit import _annotate_stim_with_detectors, _stim_path_for, jit_compile_program_to_file  # noqa: E402
from deq.transpiler.jit_library_builder import build_jit_library  # noqa: E402
from lattice_surgery import circuit_source  # noqa: E402


def compile_brickwall(directory: Path, probability: float) -> tuple[Path, stim.Circuit]:
    source = directory / "circuit.deq"
    source.write_text(
        circuit_source(3, probability, 3, 4, "Z", 5, block_seconds=0.003, use_3aux=True, noise="measurement")
    )
    merged = parse_file(str(source))
    library = build_jit_library(merged)
    jit_path = directory / "circuit.deq.jit"
    assertions = jit_compile_program_to_file(library, merged, str(jit_path), program="Brickwall")
    _annotate_stim_with_detectors(library, _stim_path_for(str(jit_path)), assertions)
    return jit_path, stim.Circuit.from_file(_stim_path_for(str(jit_path)))


def sample(jit_path: Path, output: Path, circuit: stim.Circuit, *, fixed_gauge: bool, shots: int = 200):
    summary = deq_runtime.sample_jit(jit_path, output, seed=11, shots=shots, fixed_gauge=fixed_gauge)
    data = output.read_bytes()
    if output.suffix == ".gz":
        data = gzip.decompress(data)
        assert summary["stored_bytes"] == output.stat().st_size
    assert summary["bytes_written"] == len(data)
    raw = output.with_name(output.name + ".raw")
    raw.write_bytes(data)
    measurements = stim.read_shot_data_file(path=str(raw), format="b8", num_measurements=circuit.num_measurements)
    detectors, observables = circuit.compile_m2d_converter().convert(
        measurements=measurements, separate_observables=True
    )
    return measurements, detectors, observables


def test_fixed_gauge_changes_only_gauge_bits(tmp_path: Path) -> None:
    jit_path, circuit = compile_brickwall(tmp_path, 0.01)
    assert circuit.num_detectors > 0 and circuit.num_observables > 0
    random_bits, random_detectors, random_observables = sample(
        jit_path, tmp_path / "random.b8", circuit, fixed_gauge=False
    )
    fixed_bits, fixed_detectors, fixed_observables = sample(
        jit_path, tmp_path / "fixed.b8.gz", circuit, fixed_gauge=True
    )
    assert random_detectors.any()
    assert np.array_equal(fixed_detectors, random_detectors)
    assert np.array_equal(fixed_observables, random_observables)
    assert not np.array_equal(fixed_bits, random_bits)


def test_noiseless_fixed_gauge_shots_are_identical_and_compress(tmp_path: Path) -> None:
    jit_path, circuit = compile_brickwall(tmp_path, 0)
    measurements, detectors, observables = sample(jit_path, tmp_path / "fixed.b8.gz", circuit, fixed_gauge=True)
    assert not detectors.any() and not observables.any()
    assert (measurements == measurements[0]).all()
    random_size = deq_runtime.sample_jit(jit_path, tmp_path / "random.b8.gz", seed=11, shots=200)["stored_bytes"]
    assert (tmp_path / "fixed.b8.gz").stat().st_size * 10 < random_size
