# pylint: disable=import-outside-toplevel,invalid-name,no-member
"""QDK Clifford sampler and its Stim-format compatibility lowering."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

from deqagram import QubitTarget
from deq.misc import pack_bits
from deq.proto.simulator_pb2 import ShotSample
from deq.transpiler.circuits.metadata import (
    circuit_num_measurements,
    split_stim_instruction,
)

_QDK_SEED_MASK = (1 << 32) - 1
_PAULI_TARGET_PATTERN = re.compile(r"(?P<inverted>!)?(?P<pauli>[XYZ])(?P<qubit>\d+)")
_QUBIT_TARGET_PATTERN = re.compile(r"(?P<inverted>!)?(?P<qubit>\d+)")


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
        return [self._convert_shot(shot) for shot in raw_shots]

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


def _max_qubit_index(circuit_text: str) -> int:
    maximum = -1
    for raw_line in circuit_text.splitlines():
        parts = split_stim_instruction(raw_line)
        if parts is None or parts.opcode in {
            "MPAD",
            "REPEAT",
            "SELECT",
            "PREPARE",
            "REQUIRE",
        }:
            continue
        target_text = re.sub(r"\s*\*\s*", " ", parts.targets)
        for target in target_text.split():
            match = _PAULI_TARGET_PATTERN.fullmatch(
                target
            ) or _QUBIT_TARGET_PATTERN.fullmatch(target)
            if match is not None:
                maximum = max(maximum, int(match.group("qubit")))
    return maximum


def _parse_qubit_targets(target_text: str) -> list[QubitTarget]:
    targets: list[QubitTarget] = []
    for token in target_text.split():
        match = _QUBIT_TARGET_PATTERN.fullmatch(token)
        if match is None:
            raise ValueError(f"invalid measurement target: {token!r}")
        targets.append(
            QubitTarget(
                int(match.group("qubit")), inverted=bool(match.group("inverted"))
            )
        )
    return targets


def _lower_heralded_channel(
    probabilities: list[float], target_text: str, ancilla: int
) -> list[str]:
    if len(probabilities) != 4:
        raise ValueError("heralded Pauli channel requires four probabilities")
    if any(not 0 <= probability <= 1 for probability in probabilities):
        raise ValueError("heralded channel probabilities must be between 0 and 1")
    total_probability = sum(probabilities)
    if total_probability > 1 + 1e-12:
        raise ValueError("heralded channel probabilities must sum to at most 1")
    if total_probability >= 1 - 1e-12:
        # QDK 1.32 can round a normalized correlated channel's total above one.
        scale = (1 - 1e-12) / total_probability
        probabilities = [probability * scale for probability in probabilities]

    lines: list[str] = []
    for target in _parse_qubit_targets(target_text):
        if target.inverted:
            raise ValueError("heralded channel targets cannot be inverted")
        lines.append(f"R {ancilla}")
        remaining = 1.0
        branch_index = 0
        for pauli, probability in zip("IXYZ", probabilities, strict=True):
            if probability == 0:
                continue
            conditional_probability = probability / remaining
            opcode = "E" if branch_index == 0 else "ELSE_CORRELATED_ERROR"
            targets = f"X{ancilla}" + (
                f" {pauli}{target.index}" if pauli != "I" else ""
            )
            lines.append(f"{opcode}({conditional_probability:.17g}) {targets}")
            remaining = max(0.0, remaining - probability)
            branch_index += 1
        lines.append(f"M {ancilla}")
    return lines


def _lower_mpad(arguments: str | None, target_text: str, ancilla: int) -> list[str]:
    probability = float(arguments) if arguments is not None else None
    if probability is not None and not 0 <= probability <= 1:
        raise ValueError("MPAD probability must be between 0 and 1")
    lines: list[str] = []
    for target in _parse_qubit_targets(target_text):
        if target.inverted or target.index not in {0, 1}:
            raise ValueError("MPAD targets must be literal 0 or 1")
        lines.append(f"R {ancilla}")
        if probability is not None:
            lines.append(f"X_ERROR({probability:.17g}) {ancilla}")
        lines.append(f"M {'!' if target.index else ''}{ancilla}")
    return lines


def _lower_instruction(
    opcode: str, arguments: str | None, target_text: str, ancilla: int
) -> list[str] | None:
    if opcode == "MPAD":
        return _lower_mpad(arguments, target_text, ancilla)
    if opcode == "HERALDED_ERASE":
        if arguments is None:
            raise ValueError("HERALDED_ERASE requires one probability")
        probability = float(arguments)
        return _lower_heralded_channel([probability / 4] * 4, target_text, ancilla)
    if opcode == "HERALDED_PAULI_CHANNEL_1":
        if arguments is None:
            raise ValueError("HERALDED_PAULI_CHANNEL_1 requires four probabilities")
        return _lower_heralded_channel(
            [float(value) for value in arguments.split(",")], target_text, ancilla
        )
    return None


def lower_for_qdk(circuit_text: str) -> str:
    """Temporarily lower MPAD and heralded channels for QDK 1.32.

    Other instructions pass through unchanged for QDK to validate. Remove these
    rewrites when QDK preserves MPAD results and supports the heralded channels.
    """
    ancilla = _max_qubit_index(circuit_text) + 1
    lowered_lines: list[str] = []
    changed = False
    for raw_line in circuit_text.splitlines():
        parts = split_stim_instruction(raw_line)
        if parts is None:
            lowered_lines.append(raw_line)
            continue
        lowered = _lower_instruction(
            parts.opcode,
            parts.arguments,
            parts.targets,
            ancilla,
        )
        if lowered is None:
            lowered_lines.append(raw_line)
            continue
        changed = True
        if parts.comment is not None and lowered:
            lowered[0] += f"  # {parts.comment}"
        lowered_lines.extend(lowered)
    return "\n".join(lowered_lines) if changed else circuit_text
