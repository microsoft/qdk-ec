"""Stim-free tests for the internal gate registry and QDK backend."""

from __future__ import annotations

import builtins
import subprocess
import sys

import pytest

from deq.sampler import QdkCompiledSampler, StimCompiledSampler
from deq.transpiler.circuits.metadata import instruction_num_measurements
from deq.transpiler.circuits.gates import GATE_DATA, GateData, gate_data

_NOISE_ARGUMENTS = {
    "DEPOLARIZE1": "0.1",
    "DEPOLARIZE2": "0.1",
    "E": "0.1",
    "ELSE_CORRELATED_ERROR": "0.1",
    "HERALDED_ERASE": "0.1",
    "HERALDED_PAULI_CHANNEL_1": "0.01,0.02,0.03,0.04",
    "I_ERROR": "0.1",
    "II_ERROR": "0.1",
    "PAULI_CHANNEL_1": "0.01,0.02,0.03",
    "PAULI_CHANNEL_2": ",".join(["0.001"] * 15),
    "X_ERROR": "0.1",
    "Y_ERROR": "0.1",
    "Z_ERROR": "0.1",
}


def _representative_circuit(name: str) -> str:
    metadata = GATE_DATA[name]
    special = {
        "REPEAT": "REPEAT 2 {\nM 0\n}",
        "DETECTOR": "R 0\nM 0\nDETECTOR rec[-1]",
        "OBSERVABLE_INCLUDE": "R 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]",
        "QUBIT_COORDS": "QUBIT_COORDS(1,2) 0",
        "SHIFT_COORDS": "SHIFT_COORDS(1,2)",
        "TICK": "TICK",
        "MPAD": "MPAD 0",
        "E": "E(0.1) X0 Z1",
        "ELSE_CORRELATED_ERROR": "E(0.1) X0\nELSE_CORRELATED_ERROR(0.1) Z0",
    }
    if name in special:
        return special[name]
    if name in {"MPP", "SPP", "SPP_DAG"}:
        return f"{name} X0*Y1"

    arity = 2 if metadata.is_two_qubit_gate else 1
    arguments = _NOISE_ARGUMENTS.get(name)
    argument_text = f"({arguments})" if arguments is not None else ""
    targets = " ".join(str(index) for index in range(arity))
    return f"{name}{argument_text}{' ' if targets else ''}{targets}"


def test_registry_is_complete_and_aliases_resolve() -> None:
    assert len(GATE_DATA) == 81
    for metadata in GATE_DATA.values():
        assert isinstance(metadata, GateData)
        for alias in metadata.aliases:
            assert gate_data(alias) is metadata


@pytest.mark.parametrize(
    ("instruction", "expected"),
    [
        ("M 0 1", 2),
        ("M[test](0.1) !0 1", 2),
        ("M[tag with spaces](0.1) !0 1 # trailing comment", 2),
        ("M[tag{#inside] 0", 1),
        ("MRX 0 1", 2),
        ("MXX 0 1 2 3", 2),
        ("MPP X0*X1 Y2", 2),
        ("MPP X0 * X1 Y2", 2),
        ("MPAD 0 1 0", 3),
        ("HERALDED_ERASE(0.1) 0 1", 2),
        ("HERALDED_PAULI_CHANNEL_1(0.1,0,0,0) 0", 1),
        ("HERALDED_PAULI_CHANNEL_1(0.1, 0.2, 0.3, 0.4) 0", 1),
        ("DEPOLARIZE1(0.1) 0 1", 0),
        ("# M 0", 0),
    ],
)
def test_instruction_num_measurements(instruction: str, expected: int) -> None:
    assert instruction_num_measurements(instruction) == expected


@pytest.mark.parametrize("name", sorted(GATE_DATA))
def test_qdk_sampler_compiles_every_registered_gate(name: str) -> None:
    sampler = QdkCompiledSampler(_representative_circuit(name), seed=97)
    assert len(sampler.sample(1)) == 1


@pytest.mark.parametrize(
    "name",
    sorted(GATE_DATA.keys() - {"HERALDED_ERASE", "HERALDED_PAULI_CHANNEL_1", "MPAD"}),
)
def test_qdk_1_32_compiles_supported_gates_natively(name: str) -> None:
    import qdk.stim

    qdk.stim.compile(_representative_circuit(name), None)


def test_core_deq_works_when_stim_is_unavailable() -> None:
    script = r'''
import builtins
original_import = builtins.__import__
def blocked(name, *args, **kwargs):
    if name == "stim" or name.startswith("stim."):
        raise ImportError("stim intentionally unavailable")
    return original_import(name, *args, **kwargs)
builtins.__import__ = blocked

import deq.cli
from deq.circuit.parser import parse
from deq.transpiler.jit_library_builder import build_jit_library
from deq.cli.sample import _sample_stim_text

source = """
CODE C [[1,1,1]] { LOGICAL X0 Z0 }
GADGET G { INPUT C 0 H 0 OUTPUT C 0 }
"""
library = build_jit_library(parse(source))
assert len(library.gadget_types) == 1
assert len(_sample_stim_text("H 0\nM 0", 4, 7)) == 4
'''
    subprocess.run([sys.executable, "-c", script], check=True)


def test_explicit_stim_backend_import_is_lazy(monkeypatch) -> None:
    original_import = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name == "stim":
            raise ImportError("blocked")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked)
    with pytest.raises(RuntimeError, match="optional 'stim' package"):
        StimCompiledSampler("M 0", seed=1)
