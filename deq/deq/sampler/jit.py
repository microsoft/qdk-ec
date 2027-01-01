"""Sampler drawing a compiled ``.deq.jit`` program's shots from its JIT error model."""

from __future__ import annotations

import os
import tempfile

from deq.proto.simulator_pb2 import ShotSample
from deq.proto.util_pb2 import BitVector

_SEED_MASK = (1 << 64) - 1
_B8_BIT_REVERSE = bytes(int(f"{value:08b}"[::-1], 2) for value in range(256))


class JitCompiledSampler:
    """Sampler backed by ``deq_runtime.sample_jit``, the streaming JIT error-model sampler.

    ``jit_path`` names a ``.deq.jit`` library, optionally gzip-compressed, that
    embeds a program (``deq transpile --program``). No stabilizer simulation is
    run: errors are drawn from the gadgets' JIT error rows, measurements are
    solved from the sampled check flips, and logical readouts take the values
    fixed by the program's ``ASSERT_EQ`` statements (uniform random otherwise).
    Losses of a program compiled with a loss model are sampled too: a lost
    measurement reads 0 and is set in the shot's loss mask.

    With ``fixed_gauge``, measurements and readouts left free by the checks and
    assertions are 0 instead of random. ``threads`` sets the sampling and
    compression threads (0 uses every available CPU); it does not change the
    samples of a seed. The first batch uses ``seed`` itself and
    batch ``k`` uses ``seed + k`` modulo 2**64, so successive batches differ.
    """

    def __init__(
        self,
        jit_path: str | os.PathLike[str],
        seed: int | None,
        *,
        fixed_gauge: bool = False,
        threads: int = 0,
    ) -> None:
        try:
            import deq_runtime
        except ImportError as error:
            raise RuntimeError(
                "the jit simulator requires the 'deq_runtime' package"
            ) from error
        if seed is not None and not 0 <= seed <= _SEED_MASK:
            raise ValueError("the jit simulator's seed must be between 0 and 2**64 - 1")

        self._sample_jit = deq_runtime.sample_jit
        self._jit_path = jit_path
        self._base_seed = seed
        self._fixed_gauge = fixed_gauge
        self._threads = threads
        self._batch_index = 0
        self._next_shot = 0

    def sample(self, shots: int) -> list[ShotSample]:
        first_shot = self._next_shot
        with tempfile.TemporaryDirectory() as directory:
            samples_path = os.path.join(directory, "samples.b8")
            loss_path = os.path.join(directory, "loss.b8")
            summary = self.sample_to_file(samples_path, shots, loss_path=loss_path)
            with open(samples_path, "rb") as source:
                data = source.read()
            with open(loss_path, "rb") as source:
                loss_data = source.read()
        measurement_count = summary["measurements_per_shot"]
        width = (measurement_count + 7) // 8
        if not len(data) == len(loss_data) == width * summary["shots"]:
            raise RuntimeError(
                "jit sample file does not match the reported shot dimensions"
            )

        def bits(source: bytes, index: int) -> BitVector:
            shot = source[index * width : (index + 1) * width]
            return BitVector(
                size=measurement_count, data=shot.translate(_B8_BIT_REVERSE)
            )

        samples = []
        for index in range(summary["shots"]):
            sample = ShotSample(outcomes=bits(data, index), shot=first_shot + index)
            loss_mask = bits(loss_data, index)
            if any(loss_mask.data):
                sample.loss_mask.CopyFrom(loss_mask)
            samples.append(sample)
        return samples

    def sample_to_file(
        self,
        path: str | os.PathLike[str],
        shots: int,
        *,
        loss_path: str | os.PathLike[str] | None = None,
    ) -> dict[str, int]:
        """Stream ``shots`` shots to ``path`` in Stim's ``b8`` format.

        A ``path`` ending in ``.gz`` is gzip-compressed while it is written. The
        shots are not held in memory, so this suits programs and shot counts
        far larger than RAM. ``loss_path`` receives the loss mask in the same
        format; without it, a program that can lose qubits raises ``ValueError``.
        Consumes one batch seed, like ``sample``. Returns
        the runtime's summary, including ``seed``, ``shots``,
        ``measurements_per_shot`` and ``loss_measurements``.
        """
        batch_seed = (
            (self._base_seed + self._batch_index) & _SEED_MASK
            if self._base_seed is not None
            else None
        )
        self._batch_index += 1
        self._next_shot += shots
        return self._sample_jit(
            self._jit_path,
            path,
            seed=batch_seed,
            shots=shots,
            fixed_gauge=self._fixed_gauge,
            threads=self._threads,
            loss_output=loss_path,
        )
