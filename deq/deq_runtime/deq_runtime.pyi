"""Type stubs for the `deq_runtime` Rust extension module.

The `Runtime` class brings up the configured decoder, coordinator and
(optional) controller services in process. Services are exposed through
namespaced sub-objects (`runtime.coordinator`, `runtime.jit_controller`).
All RPC-style methods are coroutines and accept raw protobuf-serialized
bytes; the higher-level wrapper in `deq.runtime` adds typed conversions on
top.
"""

import asyncio
import os
import types
from collections.abc import Callable, Mapping, Sequence
from typing import Optional, final


HAS_STIM: bool
"""Whether this build includes Stim (the ``stim`` Cargo feature).

Without Stim, the ``"stim"`` and ``"preselect"`` :class:`Sampler` backends,
the ``preselect`` simulator, and the ``"stim"`` circuit sampler of the static
and jit-static simulators are unavailable; QDK sampling still works. Windows
ARM64 wheels are built without Stim.
"""

HAS_PYMATCHING: bool
"""Whether this build includes the ``"pymatching"`` decoder (the ``pymatching``
Cargo feature, PyMatching's sparse-blossom matching). Windows ARM64 builds
never include it.
"""


def static_jit_compile(jit_library: bytes) -> bytes:
    """Compile a serialized JitLibrary with independently materialized types."""
    ...


def static_jit_compile_compact(jit_library: bytes) -> bytes:
    """Compile a serialized JitLibrary with shared types and per-instance bindings."""
    ...


def cli_run(*args: str, **kwargs: str) -> None: ...


def builtin_sampler(name: str) -> types.ModuleType:
    """Return the compile-time-embedded sampler adapter ``name`` as a module.

    For example, ``builtin_sampler("qdk_sampler").lower_for_qdk`` is the
    lowering the ``"qdk"`` sampler applies before QDK compiles a circuit.
    Raises :class:`ValueError` for an unknown name.
    """
    ...


class DecodingHypergraph:
    vertex_num: int
    hyperedges: list["Hyperedge"]


class Hyperedge:
    vertices: list[int]
    probability: float
    observable_flips: Optional[list[int]]


class LossSite:
    source_edges: list[int]
    continuation_edges: list[int]
    children: list[int]
    probability: float
    heralds: list[int]


class LossInfo:
    sites: list["LossSite"]


class Coordinator:
    """Coordinator (`deq.bin`) interface for the in-process runtime.

    Obtain instances via :attr:`Runtime.coordinator`.
    """

    async def load_library(self, library: bytes) -> None:
        """Load a `deq.bin.Library` (protobuf-serialized) into the coordinator."""
        ...

    async def memory_stats(self) -> bytes:
        """Return serialized MemoryStats, including library-type counts, without collecting."""
        ...

    async def execute(self, instruction: bytes) -> int:
        """Submit a `deq.bin.Instruction` (protobuf-serialized).

        Returns the assigned id (gid / cid / eid depending on the
        instruction kind).
        """
        ...

    async def decode(self, outcomes: bytes) -> bytes:
        """Submit `deq.coordinator.Outcomes` (protobuf-serialized).

        Returns `deq.coordinator.Readouts` as protobuf-serialized bytes;
        parse with `coordinator_pb2.Readouts.FromString`.
        Includes per-gadget syndrome_count, correction_count, and
        correction_weight. Raises RuntimeError on decode failure.
        """
        ...

    async def reset(
        self,
        reset_library: bool = False,
        reset_decoder_service: bool = False,
        custom: str = "",
    ) -> None:
        """Reset the coordinator state."""
        ...


class JitController:
    """JIT controller (`deq.jit`) interface for dynamic-circuit decoding.

    Obtain instances via :attr:`Runtime.jit_controller` (which raises
    ``AttributeError`` if the runtime was not constructed with
    ``controller="jit"``).
    """

    async def load_library(self, library: bytes) -> None:
        """Load a `deq.jit.JitLibrary` (protobuf-serialized)."""
        ...

    async def memory_stats(self) -> bytes:
        """Return serialized coordinator/compiler MemoryStats, including library-type counts."""
        ...

    async def execute(self, instruction: bytes) -> int:
        """Compile and execute a `deq.jit.JitInstruction`. Returns the gid.

        Background attachment failures surface as RuntimeError on pending or
        subsequent operations until a successful reset.
        """
        ...

    async def batch_execute(self, instructions: list[bytes]) -> list[int]:
        """Compile and execute a batch of JIT instructions, respecting
        connector-based dependencies. All instructions must specify a
        non-zero gid. Returns gids in input order. Raises ValueError for invalid
        batches, or RuntimeError for execution failures and cancellation.
        """
        ...

    async def decode(self, outcomes: bytes) -> bytes:
        """Submit outcomes for a previously-executed gadget; returns Readouts bytes."""
        ...

    async def batch_decode(self, outcomes_list: list[bytes]) -> list[bytes]:
        """Decode multiple gadgets concurrently. Returns Readouts bytes in input order."""
        ...

    async def reset(
        self,
        reset_library: bool = False,
        reset_decoder_service: bool = False,
        custom: str = "",
    ) -> None:
        """Cancel pending tasks and clear the shot's failure after successful reset.

        Compiled type caches survive unless reset_library is True.
        """
        ...


class Runtime:
    """In-process deq runtime.

    Parameters mirror the `deq server` CLI; pass `None` (or omit) to accept
    defaults.

    Args:
        decoder: Decoder algorithm name. Examples: `"black-box-naive"`,
            `"black-box-relay-bp"`, `"black-box-tesseract"`, `"mock"`.
        decoder_config: JSON-encoded decoder configuration.
        gap_decoder: Optional decoder for forced-gap alternatives; omitted gap
            options reuse the primary decoder instance and configuration.
        gap_decoder_config: JSON-encoded gap decoder configuration. If only this
            is supplied, use the primary decoder's type with this configuration.
            Both decoders share the primary decoder's Rayon pool. Supplying
            parallel here raises ValueError; set it only in decoder_config.
        coordinator: Coordinator name (`"naive"`, `"monolithic"`, `"window"`).
        coordinator_config: JSON-encoded coordinator configuration.
        controller: Optional controller name (`"none"`, `"static"`, `"jit"`).
        controller_config: JSON-encoded controller configuration.
    """

    def __init__(
        self,
        *,
        decoder: Optional[str] = None,
        decoder_config: Optional[str] = None,
        gap_decoder: Optional[str] = None,
        gap_decoder_config: Optional[str] = None,
        coordinator: Optional[str] = None,
        coordinator_config: Optional[str] = None,
        controller: Optional[str] = None,
        controller_config: Optional[str] = None,
    ) -> None: ...

    @property
    def coordinator(self) -> Coordinator:
        """Coordinator (`deq.bin`) interface. Always available."""
        ...

    @property
    def jit_controller(self) -> JitController:
        """JIT controller (`deq.jit`) interface for dynamic circuits.

        Raises `AttributeError` if `controller="jit"` was not passed at
        construction.
        """
        ...

    def has_jit_controller(self) -> bool:
        """True iff a JIT controller is configured."""
        ...

    async def bind(self, addr: str = "[::]:0") -> str:
        """Optionally bind a gRPC server so external clients can connect.

        Returns the URL clients should use to connect.
        """
        ...

    def bound_port(self) -> Optional[int]:
        """Return the bound gRPC port, or None if not bound."""
        ...

    async def shutdown(self) -> None:
        """Shut down the optional gRPC server and wait for it to finish."""
        ...


def sample_jit(
    jit_path: str | os.PathLike[str],
    output_path: str | os.PathLike[str],
    *,
    seed: Optional[int] = None,
    shots: int = 1,
    fixed_gauge: bool = False,
    threads: int = 0,
    loss_output: Optional[str | os.PathLike[str]] = None,
) -> dict[str, int]:
    """Stream physical measurement samples of a ``.deq.jit`` program to a file.

    The program is read and the samples are written incrementally, so memory
    does not grow with the program. ``jit_path`` may be gzip-compressed. Errors are drawn from the gadgets' JIT
    error rows (rows linked by ``metadata["co"]`` are mutually exclusive), errors that
    invert ``@CLIFFORD_PROXY`` rotations add outcomes from the exact native law, and
    measurement values are solved from the sampled check flips. When gadgets
    carry a ``loss_model``, physical qubit losses are propagated across ports
    and their Pauli-envelope error generators are sampled uniformly over GF(2).
    Lost measurements are written as ``0``; ``loss_output`` receives the loss mask,
    also in ``b8`` format, and is required for a program that can lose qubits. The
    envelope is an approximation: which measurements are lost is exact, but the
    others are as random as if the state of a lost qubit did not matter. Logical
    readouts take the values fixed by the program's ``ASSERT_EQ`` statements
    and are uniform random otherwise, so an incorrect assertion produces
    unphysical samples. The output uses Stim's ``b8`` format: measurements in
    program order, LSB first, each shot padded to a whole byte.

    With ``fixed_gauge``, measurements and readouts left free by the checks
    and assertions are 0 instead of random; the sampled errors of a seed are
    unchanged. An ``output_path`` (or ``loss_output``) ending in ``.gz`` is
    gzip-compressed.

    Gadgets are sampled on ``threads`` threads (0 uses every available CPU)
    as soon as their inputs are ready; each gadget draws from its own random
    streams, so the samples of a seed do not depend on ``threads``.

    Returns ``seed``, ``shots``, ``gadgets_per_shot``,
    ``measurements_per_shot``, ``readouts_per_shot``, ``errors`` (sampled
    error events over all shots), ``losses`` (originated physical qubit-loss
    events), ``loss_measurements`` (heralded lost measurements),
    ``bytes_written`` (uncompressed), and
    ``stored_bytes`` (the output file's size).
    """
    ...


@final
class AppliedGadget:
    """One gadget that a :class:`JitSamplerSession` has sampled."""

    @property
    def gid(self) -> int:
        """The id by which later gadgets refer to this gadget's output ports."""

    @property
    def measurements(self) -> bytes:
        """The measurements, packed as in :func:`sample_jit`."""

    @property
    def measurement_count(self) -> int: ...

    @property
    def readouts(self) -> list[bool]:
        """The logical readouts without any error: what a decoder should answer."""

    @property
    def attempts(self) -> int:
        """How often the gadget was attempted; 1 without ``max_attempts``."""

    @property
    def loss_mask(self) -> bytes:
        """Which measurements were lost, packed like ``measurements``.

        A lost measurement reads 0. Lost qubits stay lost in later gadgets until they are reset.
        """


class JitSamplerSession:
    """Sample a program one gadget at a time, deciding each gadget after seeing earlier measurements.

    :func:`sample_jit` streams a program that is already written. A session needs no program: each
    :meth:`apply` samples one gadget of ``jit_path`` immediately, so control flow such as feed-forward
    corrections and repeat-until-success loops can depend on its measurements. The gadget types are
    compiled once and shared by all shots. Errors and native outcomes of ``@CLIFFORD_PROXY`` rotations
    are those of :func:`sample_jit`; logical readouts are uniformly random, as without ``ASSERT_EQ``,
    unless the gadget's checks determine them or :meth:`apply` is given values for them.

    Gadgets have no modifiers here. A Pauli correction that depends on the readouts of other gadgets
    (``remote_conditional_correction`` in a written program) is up to the caller. One thread at a
    time may use a session.
    """

    def __init__(self, jit_path: str | os.PathLike[str], *, seed: Optional[int] = None) -> None: ...

    def restart(self, *, seed: Optional[int] = None) -> None:
        """Discard the current shot and start another. Gadget ids start from 1 again."""
        ...

    def apply(
        self,
        gadget: str,
        inputs: list[tuple[int, int]] = ...,
        *,
        max_attempts: Optional[int] = None,
        readouts: Optional[list[Optional[bool]]] = None,
    ) -> AppliedGadget:
        """Sample ``gadget`` on the output ports ``inputs``, given as ``(gadget_id, port)``.

        With ``max_attempts``, a gadget without input ports is attempted until its finished checks all
        pass, and ``ValueError`` is raised if none of the attempts succeeds. A gadget with a loss
        model cannot be post-selected.

        Other Python threads can run meanwhile.

        If this raises, ``inputs`` stay available for another gadget.

        ``readouts`` assumes a noiseless value for each logical readout of the gadget, or None for a
        random one, as ``ASSERT_EQ`` does in a written program. The session does not track the logical
        state: pass the values that earlier readouts determine. A wrong value yields samples that no
        physical circuit could produce.
        """
        ...


class LiveMachine:
    """A simulated quantum computer for a program that decides what to do from the outcomes so far.

    **Unstable:** this class and the other ``Live`` classes may change in any release.

    It runs the gadgets of ``jit_path`` on patches with the numbers from 0 to ``qubits - 1``, in threads of
    its own. A cycle takes ``cycle_seconds`` from now on, or no time if that is None: then every outcome is
    there as soon as it is sampled.

    ``cycles`` has the number of outcomes that arrive at the end of each cycle of a gadget, for example
    ``{"Merge": [13, 13, 20]}``. Other gadgets take one cycle. ``kept`` has for each output port the position
    of its qubit among those of the gadget; without it, they are the first ones. A patch that waits goes
    through the gadgets of ``idle``, or else waits without errors.

    ``tester`` is called with the name and the qubits of every gadget, in the order of the program on each
    qubit, and returns the true value of each logical readout, or None for a random one. It may return None
    for a gadget without readouts. It knows what the program must not know, so the program should not see it.
    It must not call its machine, which raises ``ValueError``, or wait for another thread that does.

    ``partitions`` divides the qubits among threads; by default, one thread has all of them. Each thread can
    have ``capacity`` gadgets on their way, without those that are inserted. Outcomes depend on ``seed``, but not on ``partitions``.

    A Python program takes some 100 microseconds to react. Use the Rust module ``live`` for faster machines.
    """

    def __init__(
        self,
        jit_path: str | os.PathLike[str],
        qubits: int,
        *,
        cycle_seconds: Optional[float] = None,
        seed: Optional[int] = None,
        cycles: Mapping[str, Sequence[int]] = ...,
        kept: Mapping[str, Sequence[int]] = ...,
        idle: Sequence[str] = ...,
        tester: Optional[Callable[[str, list[int]], Optional[Sequence[Optional[bool]]]]] = None,
        partitions: Optional[Sequence[Sequence[int]]] = None,
        capacity: int = 4096,
    ) -> None: ...

    def apply(
        self,
        gadget: str,
        qubits: Sequence[int],
        *,
        start: Optional[int] = None,
        readouts: Sequence[Optional[bool]] = ...,
    ) -> "asyncio.Future[LiveOutcomes]":
        """Ask for a gadget, and await its outcomes, which are there after its last cycle.

        The gadget takes its place in this call, not when somebody awaits it: after all earlier ones on its
        qubits, and not before the next cycle. ``start`` asks for a certain cycle instead. ``readouts``
        states logical readouts like the tester, and counts more.

        Raises ``ValueError`` if the gadget does not fit, and ``RuntimeError`` if the machine has stopped or
        too many gadgets are on their way.
        """
        ...

    def free(self, qubit: int) -> int:
        """The first cycle that no gadget on ``qubit`` takes."""
        ...

    def now(self) -> int:
        """How many cycles are over."""
        ...

    async def wait(self, over: int) -> None:
        """Wait until so many cycles are over. Raises ``RuntimeError`` if the machine ends before."""
        ...

    async def room(self, qubits: Sequence[int], ahead: int) -> None:
        """Wait until the qubits are busy for at most ``ahead`` more cycles."""
        ...

    async def stop(self) -> dict[str, float]:
        """End the machine after all gadgets that somebody has asked for.

        Returns the number of ``operations`` and of ``inserted`` idle gadgets, how many of both were
        ``late``, by how much at most (``latest_seconds``), and for how many cycles patches have waited
        without errors (``gap``).
        """
        ...


class LiveOutcomes:
    """The outcomes of a gadget on a :class:`LiveMachine`."""

    id: int
    gadget: str
    qubits: list[int]
    inputs: list[tuple[int, int]]
    """Where the patches come from, as ``(id, output port)``."""
    cycles: tuple[int, int]
    """The first cycle, and the one after the last."""
    measurements: bytes
    """Packed like those of :func:`sample_jit`."""
    loss_mask: bytes
    """Which measurements were lost, packed in the same way. They read 0."""
    late_seconds: float
    """For how long the latest outcomes had been due when they were sampled."""
    inserted: list["LiveOutcomes"]
    """Those of the idle gadgets in which the patches have waited. To get them makes an object for each."""

    def fired_checks(self) -> list[int]:
        """The checks that have fired, for a gadget that takes no patches, such as a factory.

        Raises ``ValueError`` for other gadgets, whose checks depend on earlier outcomes.
        """
        ...


class LiveDecoder:
    """Passes the outcomes of a live program to the JIT controller of a :class:`Runtime`.

    The controller needs the gadgets of the same ``.deq.jit`` file, and must not get any from elsewhere.
    """

    def __init__(self, controller: JitController, machine: LiveMachine) -> None: ...

    def submit(self, outcomes: LiveOutcomes) -> "asyncio.Future[bytes]":
        """Decode a gadget and the idle gadgets before it, and await its serialized ``Readouts``.

        Decoding begins in this call. Submit every gadget once, in any order, but leave out those that the
        program has discarded. Readouts can need the outcomes of later gadgets.
        """
        ...


def sample_survivors(
    jit_path: str | os.PathLike[str],
    gadget: str,
    *,
    attempts: int,
    seed: Optional[int] = None,
    threads: int = 0,
    reject_unfinished: bool = False,
) -> list[tuple[list[int], list[int], list[int], int]]:
    """Count the attempts of one gadget that flip none of its finished checks, by their flips.

    For gadgets without input ports that are retried until every check passes, such as
    magic-state cultivation. An attempt is rejected at the first flipped finished check, like
    by ``JitSamplerSession.apply(max_attempts=...)``, and no measurements are synthesized, which
    makes it far cheaper than an attempt of :func:`sample_jit`. ``PRESELECT`` statements are not
    part of ``jit_path`` and reject nothing. The errors are the same, including the
    exact native outcomes of ``@CLIFFORD_PROXY`` rotations. Only the gadget and port types of
    ``jit_path`` are read; it needs no program. A gadget with a loss model is rejected.

    Returns ``(readout_flips, residual, unfinished_flips, count)`` for each combination that
    occurs. ``residual`` lists the flipped output observables, and ``unfinished_flips`` the flipped
    unfinished checks of the output port, which the next gadget would report. They are part of the
    syndrome that a decoder needs to correct ``residual``. With ``reject_unfinished``, such an
    attempt is rejected, too, as if the output were measured without errors. Results do not depend
    on ``threads`` (0 uses every available CPU).
    """
    ...


class Sampler:
    """Low-level Rust binding for the measurement sampler.

    Accepts a Stim circuit source string; the concrete backend is chosen
    via the ``simulator`` argument and configured via ``simulator_config``,
    mirroring the decoder/coordinator/controller selection on
    :class:`Runtime`. Recognized backends:

    * ``"qdk"`` (default) — QDK's loss-aware stabilizer simulator through
      the builtin ``@qdk_sampler`` adapter; needs the ``qdk`` Python
      package. Accepts ``batch_size``, ``loss_config``, and
      ``simulation_type`` (QDK's ``type``). Lowers ``MPAD`` and heralded
      channels, which QDK 1.32 lacks, without changing measurement indices.
    * ``"stim"`` — Stim's compiled measurement sampler.
    * ``"preselect"`` — Tableau-based Stim sampler with
      retry-from-checkpoint semantics; runs each SELECT block natively.

    ``"qdk"`` and ``"stim"`` resample each shot until every
    ``SELECT { ... REQUIRE ... }`` block passes (QDK v1.30+). Every backend
    accepts ``preselect_max_attempts``. ``"stim"`` and ``"preselect"`` need
    a build with Stim (:data:`HAS_STIM`).

    The high-level :class:`deq.runtime.Sampler` wraps this class — it
    transpiles ``.deq`` programs to Stim before delegating sampling here.
    Use the high-level wrapper unless you have a Stim circuit string in
    hand and want to bypass the deq toolchain.
    """

    def __init__(
        self,
        circuit: str,
        *,
        simulator: Optional[str] = None,
        simulator_config: Optional[str] = None,
        seed: Optional[int] = None,
        skip_shots: int = 0,
    ) -> None: ...

    def sample(self, num_shots: int) -> list[bytes]:
        """Sample ``num_shots`` shots. Returns a list of protobuf-serialized
        :class:`deq.proto.simulator_pb2.ShotSample` byte strings, each
        carrying the flat ``outcomes`` field and, for ``"qdk"``, the
        ``loss_mask``. Callers that want
        per-gadget chunks should slice it themselves (see
        :meth:`deq.runtime.Sampler.split_outcomes`).
        """
        ...
