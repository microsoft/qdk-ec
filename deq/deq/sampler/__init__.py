"""Selectable circuit-sampling backends, independent of the command-line interface.

Backend dependencies are loaded when constructing a sampler, not when importing
this package. Each implementation compiles a circuit once and samples it in batches.
"""

from collections.abc import Sequence
from enum import Enum
from typing import Protocol

from deq.sampler.qdk import QdkCompiledSampler
from deq.sampler.stim import StimCompiledSampler

__all__ = [
    "CompiledSampler",
    "QdkCompiledSampler",
    "Simulator",
    "StimCompiledSampler",
    "compile_sampler",
]


class Simulator(Enum):
    """Available circuit-sampling backends."""

    qdk = "qdk"
    stim = "stim"


class CompiledSampler(Protocol):
    """Backend-independent compiled sampler returning one measurement row per shot."""

    def sample(self, shots: int) -> Sequence[Sequence[bool]]: ...


def compile_sampler(
    circuit_text: str, seed: int | None, simulator: Simulator | str
) -> CompiledSampler:
    """Compile Stim-format ``circuit_text`` with the selected backend."""
    simulator_name = simulator.value if isinstance(simulator, Simulator) else simulator
    if simulator_name == "qdk":
        return QdkCompiledSampler(circuit_text, seed)
    if simulator_name == "stim":
        return StimCompiledSampler(circuit_text, seed)
    raise ValueError(f"unknown simulator: {simulator_name!r}")
