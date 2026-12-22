"""Selectable circuit-sampling backends, independent of the command-line interface.

Backend dependencies are loaded when constructing a sampler, not when importing
this package. Each implementation compiles a circuit once and samples it in batches.
"""

from collections.abc import Mapping, Sequence
from enum import Enum
from typing import Protocol

from deq.misc import split_sample
from deq.proto.simulator_pb2 import ShotSample
from deq.sampler.qdk import QdkCompiledSampler
from deq.sampler.stim import StimCompiledSampler

__all__ = [
    "CompiledSampler",
    "QdkCompiledSampler",
    "Simulator",
    "ShotSample",
    "StimCompiledSampler",
    "compile_sampler",
    "split_sample",
]


class Simulator(Enum):
    """Available circuit-sampling backends."""

    qdk = "qdk"
    stim = "stim"


class CompiledSampler(Protocol):
    """Compiled sampler returning packed outcomes and optional loss flags per shot.

    A set loss flag marks an unreliable outcome, not a measured zero. Loss-aware
    backends use zero placeholders; the decoder coordinator handles imputation.
    """

    def sample(self, shots: int) -> Sequence[ShotSample]: ...


def compile_sampler(
    circuit_text: str,
    seed: int | None,
    simulator: Simulator | str,
    loss_config: Mapping[str, str] | None = None,
) -> CompiledSampler:
    """Compile Stim-format ``circuit_text`` with the selected backend.

    ``loss_config`` sets QDK gate loss policies (see ``QdkCompiledSampler``).
    Stim does not simulate loss, so its backend ignores it.
    """
    simulator_name = simulator.value if isinstance(simulator, Simulator) else simulator
    if simulator_name == "qdk":
        return QdkCompiledSampler(circuit_text, seed, loss_config)
    if simulator_name == "stim":
        return StimCompiledSampler(circuit_text, seed)
    raise ValueError(f"unknown simulator: {simulator_name!r}")
