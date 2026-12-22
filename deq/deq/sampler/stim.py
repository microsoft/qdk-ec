"""Optional Stim-native circuit sampler."""

from deq.proto.simulator_pb2 import ShotSample
from deq.proto.util_pb2 import BitVector


class StimCompiledSampler:
    """Optional sampler backed by Stim's compiled measurement sampler."""

    def __init__(self, circuit_text: str, seed: int | None) -> None:
        try:
            import stim
        except ImportError as error:
            raise RuntimeError(
                "the stim simulator requires the optional 'stim' package; "
                "install it with: pip install 'deq[stim]'"
            ) from error

        from numpy import packbits

        self._packbits = packbits
        circuit = stim.Circuit(circuit_text)
        self._measurement_count = circuit.num_measurements
        self._sampler = (
            circuit.compile_sampler(seed=seed)
            if seed is not None
            else circuit.compile_sampler()
        )

    def sample(self, shots: int) -> list[ShotSample]:
        packed = self._packbits(self._sampler.sample(shots), axis=1, bitorder="big")
        return [
            ShotSample(
                outcomes=BitVector(size=self._measurement_count, data=row.tobytes())
            )
            for row in packed
        ]
