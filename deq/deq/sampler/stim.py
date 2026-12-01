"""Optional Stim-native circuit sampler."""

from collections.abc import Sequence


class StimCompiledSampler:
    """Optional sampler backed by Stim's compiled measurement sampler."""

    def __init__(self, circuit_text: str, seed: int | None) -> None:
        try:
            import stim
        except ImportError as error:
            raise RuntimeError(
                "the stim simulator requires the optional 'stim' package"
            ) from error

        circuit = stim.Circuit(circuit_text)
        self._sampler = (
            circuit.compile_sampler(seed=seed)
            if seed is not None
            else circuit.compile_sampler()
        )

    def sample(self, shots: int) -> Sequence[Sequence[bool]]:
        return self._sampler.sample(shots)
