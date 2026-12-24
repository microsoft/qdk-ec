"""Python sampler wrapper around the public ``qdk`` PyPI package.

Exposes the deq Python sampler protocol:

    class Sampler:
        def __init__(self, circuit_text: str, config: dict): ...
        def sample(self) -> str:
            '''Return one shot as a length-N string of '0', '1', or '-' chars.'''

The Stim circuit text is lowered for QDK compatibility (see
``lower_for_qdk``), compiled to QIR + noise inside ``qdk.stim.compile``,
and executed with the loss-aware stabilizer simulator
(``qdk.stim.run(..., type="clifford")``). QDK 1.32 adds stabilizer branching
for non-Clifford gates, so the default backend also handles rotations.
``qdk.stim.run`` returns
``List[List[Result]]`` where ``Result`` is a Rust-bound enum with members
``Zero``, ``One``, ``Loss``; this adapter converts each shot to a
length-N string of ``'0'``, ``'1'``, ``'-'`` characters before returning
it. The deq coordinator then XORs a deterministic uniformly random bit into
each marked position before feeding the shot to the decoder.

The module imports ``qdk`` only when a ``Sampler`` is constructed, so
``deq.sampler.qdk`` can reuse ``lower_for_qdk`` through
``deq_runtime.builtin_sampler("qdk_sampler")``.

The ``config`` dictionary may contain:

* ``seed`` (auto-injected by the Rust sampler): base seed for shot batches.
  Each refill hashes the seed with its batch index (``refill_seed``), so
  successive batches draw fresh shots while remaining reproducible, and
  runs with adjacent seeds share no refill.
* ``skip_shots`` (auto-injected): number of shots to discard at the start.
* ``num_measurements`` (auto-injected): expected shot length (sanity check).
* ``batch_size`` (default: 256): how many shots to draw per ``qdk.stim.run``
  call.  Larger values amortize Python call overhead at the cost of memory.
* ``type`` (default: ``"clifford"``): forwarded to ``qdk.stim.run``.
    This uses stabilizer branching for sparse non-Clifford circuits. ``"cpu"``
    selects full-state simulation for small circuits with many non-Clifford gates.
* ``loss_config``: explicit QDK gate-to-policy overrides from the selected
    platform model. Unlisted gates retain QDK's own defaults. ``deq simulate
    ler`` supplies this automatically.

Invocation options
------------------

**Default circuit sampler.** The static and jit-static simulators sample
their ``filepath`` with this adapter unless ``circuit_sampler`` is
``{"type": "stim"}``. The QDK ``circuit_sampler`` object's ``batch_size``
and ``loss_config`` become ``config`` entries, and its ``simulation_type``
becomes ``type``. The ``"qdk"`` backend of ``deq_runtime.Sampler`` uses
this adapter too.

**Recommended: the ``@qdk_sampler`` builtin sentinel.** This module is
compiled into the ``deq_runtime`` binary via a small ``builtin_samplers``
registry inside ``python_sampler.rs``, and the ``PythonSampler`` config
field ``sampler`` resolves any value beginning with ``@`` from that
registry instead of the filesystem.  So the canonical invocation is::

    python -m deq.runtime server \\
        --simulator python \\
        --simulator-config '{"filepath": "circuit.stim", "sampler": "@qdk_sampler", "py_config": {"batch_size": 1024}}'

**Loading a local copy from disk.** Any ``sampler`` value that does not
start with ``@`` is opened as a filesystem path — useful when hacking
on a customized version of this adapter::

    python -m deq.runtime server \\
        --simulator python \\
        --simulator-config '{"filepath": "circuit.stim", "sampler": "src/simulator/qdk_sampler.py", "py_config": {"batch_size": 1024}}'

**Through a standalone Rust binary (development / tests).** When invoked
via ``cargo run`` or ``cargo test``, the binary is *not* an extension
module: pyo3 must link ``libpython`` itself, and the dynamic loader needs
to find it.  Point ``LD_LIBRARY_PATH`` at the conda env's libdir::

    LD_LIBRARY_PATH="$(python -c 'import sysconfig; print(sysconfig.get_config_var(\"LIBDIR\"))'):$LD_LIBRARY_PATH" \\
        cargo run --bin deq-runtime-cli --features cli,simulator,python -- \\
        server \\
        --simulator python \\
        --simulator-config '{"filepath": "circuit.stim", "sampler": "@qdk_sampler", "py_config": {"batch_size": 1024}}'
"""

import hashlib
import re
import struct
from typing import Any

_SEED_MASK = (1 << 64) - 1

# Mirrors ``deq.transpiler.circuits.metadata.split_stim_instruction``; a deq
# test checks the two agree, since this adapter cannot import deq.
_STIM_INSTRUCTION_PATTERN = re.compile(
    r"\s*(?P<opcode>[A-Za-z_][A-Za-z_0-9]*)"
    r"(?:\[[^\]\r\n]*\])?"
    r"(?:\((?P<arguments>[^)\r\n]*)\))?"
    r"(?:[ \t]+(?P<targets>[^#\r\n]*?))?"
    r"[ \t]*(?:#(?P<comment>.*))?"
)
_PAULI_TARGET_PATTERN = re.compile(r"(?P<inverted>!)?(?P<pauli>[XYZ])(?P<qubit>\d+)")
_QUBIT_TARGET_PATTERN = re.compile(r"(?P<inverted>!)?(?P<qubit>\d+)")


def refill_seed(seed: int, batch_index: int) -> int:
    """QDK's 32-bit seed for refill ``batch_index`` of a run seeded ``seed``.

    Hashing both, rather than adding them, keeps the refills of runs with
    adjacent seeds, such as successive ``deq simulate ler`` batches, apart.
    """
    digest = hashlib.blake2b(
        struct.pack("<QQ", seed & _SEED_MASK, batch_index), digest_size=4
    ).digest()
    return int.from_bytes(digest, "little")


def _configure_loss(noise: Any, config: Any) -> None:
    from qdk.simulation import LossPolicy

    if config is None:
        return
    if not isinstance(config, dict):
        raise ValueError("loss_config must be a JSON object")
    for gate_name, policy_name in config.items():
        table = getattr(noise, gate_name)
        policy = getattr(LossPolicy, policy_name)
        table.on_loss = policy


def _split_instruction(
    text: str,
) -> tuple[str, str | None, str, str | None] | None:
    """The opcode, arguments, targets and comment of a flat instruction line."""
    match = _STIM_INSTRUCTION_PATTERN.fullmatch(text)
    if match is None:
        return None
    return (
        match.group("opcode").upper(),
        match.group("arguments"),
        (match.group("targets") or "").strip(),
        match.group("comment"),
    )


def _max_qubit_index(circuit_text: str) -> int:
    maximum = -1
    for raw_line in circuit_text.splitlines():
        parts = _split_instruction(raw_line)
        if parts is None or parts[0] in {
            "MPAD",
            "REPEAT",
            "SELECT",
            "PREPARE",
            "REQUIRE",
        }:
            continue
        target_text = re.sub(r"\s*\*\s*", " ", parts[2])
        for target in target_text.split():
            match = _PAULI_TARGET_PATTERN.fullmatch(
                target
            ) or _QUBIT_TARGET_PATTERN.fullmatch(target)
            if match is not None:
                maximum = max(maximum, int(match.group("qubit")))
    return maximum


def _parse_qubit_targets(target_text: str) -> list[tuple[int, bool]]:
    """Each target's qubit index and whether it is inverted."""
    targets: list[tuple[int, bool]] = []
    for token in target_text.split():
        match = _QUBIT_TARGET_PATTERN.fullmatch(token)
        if match is None:
            raise ValueError(f"invalid measurement target: {token!r}")
        targets.append((int(match.group("qubit")), bool(match.group("inverted"))))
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
    for qubit, inverted in _parse_qubit_targets(target_text):
        if inverted:
            raise ValueError("heralded channel targets cannot be inverted")
        lines.append(f"R {ancilla}")
        remaining = 1.0
        branch_index = 0
        for pauli, probability in zip("IXYZ", probabilities, strict=True):
            if probability == 0:
                continue
            conditional_probability = probability / remaining
            opcode = "E" if branch_index == 0 else "ELSE_CORRELATED_ERROR"
            targets = f"X{ancilla}" + (f" {pauli}{qubit}" if pauli != "I" else "")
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
    for qubit, inverted in _parse_qubit_targets(target_text):
        if inverted or qubit not in {0, 1}:
            raise ValueError("MPAD targets must be literal 0 or 1")
        lines.append(f"R {ancilla}")
        if probability is not None:
            lines.append(f"X_ERROR({probability:.17g}) {ancilla}")
        lines.append(f"M {'!' if qubit else ''}{ancilla}")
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

    Each lowered instruction records the same measurements, in the same
    order, on a scratch qubit past every qubit the circuit uses. Other
    instructions pass through unchanged for QDK to validate. Remove these
    rewrites when QDK preserves MPAD results and supports the heralded channels.
    """
    ancilla = _max_qubit_index(circuit_text) + 1
    lowered_lines: list[str] = []
    changed = False
    for raw_line in circuit_text.splitlines():
        parts = _split_instruction(raw_line)
        if parts is None:
            lowered_lines.append(raw_line)
            continue
        opcode, arguments, targets, comment = parts
        lowered = _lower_instruction(opcode, arguments, targets, ancilla)
        if lowered is None:
            lowered_lines.append(raw_line)
            continue
        changed = True
        if comment is not None and lowered:
            lowered[0] += f"  # {comment}"
        lowered_lines.extend(lowered)
    return "\n".join(lowered_lines) if changed else circuit_text


class Sampler:
    def __init__(self, circuit_text: str, config: dict[str, Any]):
        import qdk.stim
        from qdk._native import Result
        from qdk.simulation import run_qir

        self._run_qir = run_qir
        # Map each qdk Result to the single-char alphabet the deq Rust
        # sampler expects.
        self._result_char = {Result.Zero: "0", Result.One: "1", Result.Loss: "-"}
        self._src = circuit_text
        seed = config.get("seed")
        self._base_seed = int(seed) if seed is not None else None
        self._skip_shots = int(config.get("skip_shots", 0))
        self._num_measurements = int(config.get("num_measurements", 0))
        self._batch_size = int(config.get("batch_size", 256))
        self._kind = str(config.get("type", "clifford"))

        if self._batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {self._batch_size}")

        # Compile once so every refill reuses the same QIR + NoiseConfig.
        loss_config = config.get("loss_config")
        qir, noise = qdk.stim.compile(lower_for_qdk(self._src), None)
        _configure_loss(noise, loss_config)
        self._qir = qir
        self._noise = noise

        self._batch_index = 0
        self._buffer: list[str] = []

        # Discard the first `skip_shots` results so the deq simulator's
        # skip_shots semantics match what the user would see with the
        # built-in stim sampler.  `_refill()` leaves `self._buffer` in
        # reverse order (so `.pop()` yields shots in their natural order),
        # which means "drop the first N shots" == "pop N times from the
        # end of the reversed buffer".
        remaining_skip = self._skip_shots
        while remaining_skip > 0:
            if not self._buffer:
                self._refill()
            drop = min(remaining_skip, len(self._buffer))
            for _ in range(drop):
                self._buffer.pop()
            remaining_skip -= drop

    def _shot_to_str(self, shot: list[Any]) -> str:
        try:
            return "".join(self._result_char[r] for r in shot)
        except KeyError as e:
            raise RuntimeError(
                f"qdk.stim.run returned an unknown Result value: {e.args[0]!r}. "
                f"Expected one of {list(self._result_char)}."
            ) from None

    def _refill(self) -> None:
        shot_seed = (
            refill_seed(self._base_seed, self._batch_index)
            if self._base_seed is not None
            else None
        )
        self._batch_index += 1
        # Use run_qir (not qdk.stim.run) because we already compiled the Stim
        # text to QIR in __init__; qdk.stim.run would recompile every batch.
        # The NoiseConfig produced by qdk.stim.compile is passed through verbatim.
        # Returned value is List[List[Result]] -- one inner list per shot,
        # each holding `num_measurements` Result enum values.
        raw_shots = self._run_qir(
            self._qir,
            shots=self._batch_size,
            noise=self._noise,
            seed=shot_seed,
            type=self._kind,
        )
        shots = [self._shot_to_str(shot) for shot in raw_shots]
        # Reverse so .pop() yields shots in the order qdk returned them.
        shots.reverse()
        self._buffer = shots

    def sample(self) -> str:
        if not self._buffer:
            self._refill()
        shot = self._buffer.pop()
        if self._num_measurements and len(shot) != self._num_measurements:
            raise RuntimeError(
                f"qdk.stim.run returned a shot of length {len(shot)} "
                f"but the Stim circuit declares {self._num_measurements} measurements"
            )
        return shot
