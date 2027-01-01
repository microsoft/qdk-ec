# pylint: disable=import-outside-toplevel,invalid-name,no-member
"""QDK Clifford sampler and its Stim-format compatibility lowering."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from deq.misc import pack_bits
from deq.proto.simulator_pb2 import ShotSample
from deq.transpiler.circuits.metadata import circuit_num_measurements

_QDK_SEED_MASK = (1 << 32) - 1


class QdkCompiledSampler:
    """Cross-platform sampler backed by QDK's Clifford simulator.

    ``loss_config`` maps QDK gate tables to loss policies, in the
    ``QdkLossConfig.to_json_object()`` form that ``deq simulate ler`` passes to
    its QDK sampler, for example ``{"cz": "SKIP"}``. Unlisted gates keep QDK's
    own defaults.
    """

    def __init__(
        self,
        circuit_text: str,
        seed: int | None,
        loss_config: Mapping[str, str] | None = None,
    ) -> None:
        try:
            import qdk.stim
            from qdk._native import Result
            from qdk.simulation import LossPolicy, run_qir
        except ImportError as error:
            raise RuntimeError(
                "the qdk simulator requires the 'qdk' package"
            ) from error

        compatible_text = lower_for_qdk(circuit_text)
        try:
            self._qir, self._noise = qdk.stim.compile(compatible_text, None)
        except Exception as error:
            raise ValueError(
                "the qdk simulator could not compile this Stim circuit; "
                "retry with '--simulator stim' if the circuit uses syntax "
                f"not supported by this QDK version. QDK reported: {error}"
            ) from error
        for gate_name, policy_name in (loss_config or {}).items():
            getattr(self._noise, gate_name).on_loss = getattr(LossPolicy, policy_name)

        self._run_qir = run_qir
        self._result_bits = {Result.Zero: False, Result.One: True, Result.Loss: False}
        self._loss = Result.Loss
        self._measurement_count = circuit_num_measurements(circuit_text)
        self._base_seed = seed & _QDK_SEED_MASK if seed is not None else None
        self._batch_index = 0
        self._next_shot = 0

    def sample(self, shots: int) -> list[ShotSample]:
        batch_seed = (
            (self._base_seed + self._batch_index) & _QDK_SEED_MASK
            if self._base_seed is not None
            else None
        )
        self._batch_index += 1
        raw_shots = self._run_qir(
            self._qir,
            shots=shots,
            noise=self._noise,
            seed=batch_seed,
            type="clifford",
        )
        samples = [self._convert_shot(shot) for shot in raw_shots]
        for sample in samples:
            sample.shot = self._next_shot
            self._next_shot += 1
        return samples

    def _convert_shot(self, shot: Sequence[object]) -> ShotSample:
        if len(shot) != self._measurement_count:
            raise RuntimeError(
                f"qdk.stim returned {len(shot)} measurements for a circuit "
                f"declaring {self._measurement_count}"
            )
        try:
            bits = [self._result_bits[result] for result in shot]
        except KeyError as error:
            result = error.args[0]
            raise RuntimeError(
                f"qdk.stim returned an unknown measurement result: {result!r}"
            ) from None
        sample = ShotSample(outcomes=pack_bits(bits))
        loss_mask = [result == self._loss for result in shot]
        if any(loss_mask):
            sample.loss_mask.CopyFrom(pack_bits(loss_mask))
        return sample


def lower_for_qdk(circuit_text: str) -> str:
    """Temporarily lower MPAD and heralded channels for QDK 1.32.

    The lowering lives in deq-runtime's embedded ``@qdk_sampler`` adapter, which
    applies it to the circuits deq-runtime samples with QDK.
    """
    import deq_runtime

    return deq_runtime.builtin_sampler("qdk_sampler").lower_for_qdk(circuit_text)
