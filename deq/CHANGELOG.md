# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- NUMA-local decoder execution pools (`"pools"` in the decoder configuration)
  and the opt-in `compiled-window` coordinator for finite static programs.
- An automatic thread plan derived from the allowed CPU topology (NUMA nodes,
  heterogeneous core capacities, last-level caches, SMT siblings), printed by
  `deq-runtime-cli thread-plan`. Decoder `"pools": "auto"`, the compiled-window
  `worker_threads`, `cpus`, and `wait` defaults, and pools for compiled-window
  decoders without a pool configuration use it.
- Spinning compiled-window workers and owner (`wait`), and decoder pool
  `idle_spin_us`, avoiding OS wakeup and CPU idle-state exit latency.
- The compiled-window coordinator streams a timed static program larger than
  memory from its `program` configuration, planning it within `lookahead`
  gadgets on every reset with memory bounded by the lookahead and decoding
  backlog, and streams each finished frame's readouts to a subscriber. The
  static controller without `filepath` forwards inputs and resets to it, and
  the `static-stream` simulator replays offline `b8` samples at the program's
  timing, timing each readout on arrival and judging `ASSERT_EQ` metadata.
- `Readouts.latest_input_gid` reports the latest gadget whose measurements a
  readout depends on (compiled-window coordinators only).
- `generate_large_jit.py --static` writes the compact static library of a long
  brickwall, `--use-3aux`/`--noise measurement` select pairwise-measurement
  extraction and measurement-only noise, and `fast_replay.py` replays fast-DEM
  shots through the compiled-window coordinator.
- Keyword-only `@METADATA(key1=data1, key2=data2)` source annotations with nested objects, arrays,
  booleans and null, preserved in JIT/static artifacts. PROGRAM calls and REPEAT
  blocks can supply inherited instance annotations.
- PROGRAM-local `@START(at=..., duration=...)` and `@DELAY(...)` scheduling.
  Timed programs preserve source references while emitting gadgets and Stim
  measurements in stable completion-time order.
- Generic JSON-compatible metadata on model definitions, instances, and nested
  records for custom tooling.
- Simulator-owned `timing` gadget metadata and `simulate ler --strict-timing`
  with single-batch `--trace` output.
- `deq sample --fast-dem --b8 OUTPUT` (also `deq_runtime.sample_jit` and
  `deq-runtime-cli sample-jit`) streams physical measurement samples of a
  `.deq.jit` program (or `.deq` source) to a Stim `b8` file without a circuit
  simulator, in memory independent of the program length. Errors come from the JIT error rows; logical readouts take
  their `ASSERT_EQ` values or are random, so incorrect assertions yield
  unphysical samples.
- `--fixed-gauge` (`sample_jit(fixed_gauge=True)`) sets free measurements and
  unasserted readouts to 0 without changing the sampled errors, and a `.gz`
  `--b8` name compresses samples (about 31× for fixed-gauge 3aux samples);
  the `static-stream` simulator reads `.gz` samples. Gauge bits now use their own random
  stream, so seeded random-gauge samples differ from earlier builds.
- `deq sample --b8 OUTPUT` writes Stim-sampled shots to a Stim `b8` file
  instead of printing hex strings.
- `deq simulate timing LIBRARY.deq.jit SAMPLES.b8` (jit-static
  `samples_filepath`) decodes the fixed set of shots in such a file, replaying
  them at their PROGRAM completion times (`--untimed` delivers them as fast as
  possible) and reporting each shot's lateness. It streams the program and
  samples from disk with bounded memory in one runtime process and judges
  logical errors by the library's assertions.
- `.deq.jit` files may be gzip-compressed (including concatenated members);
  `sample --fast-dem`, `simulate timing`, the JIT controller, and the
  JIT-static simulator detect gzip from the file contents. Gzip support
  requires the default `simulator` feature; without it, plain files still work
  and gzip input is rejected.
- `.deq.jit` metadata for sampling: error rows of one exclusive fault
  (`PAULI_CHANNEL_1/2` targets, `E`/`ELSE_CORRELATED_ERROR` chains) are linked
  through `metadata["co"]`, and each gadget completing an `ASSERT_EQ` stores
  the reduced parity in `metadata["assertions"]`.

### Changed
- The Python parser treats decorator names as opaque and retains decorators on
  corrections. Dangling decorators now uniformly raise `ValueError` rather than
  being warned about and discarded; DEQ consumers own semantic placement checks.
- Static simulation uses the standard controller RPC interface in all modes.
  Measurement-free gadgets are ready for decoding without a timed completion
  signal; coordinators continue to enforce their data dependencies.
- Decorator numeric literals use one exact decimal representation, independent
  of decorator names. Consumers own integer/float conversion and range checks.
- **Breaking:** Check plugins receive parser-native argument values, including
  `Decimal` numbers inside nested containers. Plugins own numeric conversion and
  option validation; the registry no longer restricts numbers to signed 64-bit
  integers or binary64 floats.
- The JIT controller reads only gadget and port types from its `filepath`,
  leaving the program undecoded.
- Prepare noiseless CSS reference samples through Pauli-frame propagation
  instead of a global tableau. Fresh physical samples retain the original noise
  and measurement order; other circuits retain Stim's reference construction.
- **Breaking:** PROGRAM subprogram interfaces require explicit `INPUT` and
  `OUTPUT` declarations. Omitted declarations mean zero ports; boundary wires
  are no longer inferred. Port order follows declaration order.
- Compiling and canonicalizing large programs is faster, with
  byte-identical output. Error rows are projected through per-measurement indices,
  Pauli conversions visit only non-identity qubits, flow analysis builds its
  symplectic system sparsely, the Heisenberg walk applies whole instructions,
  `merge` resolves checks and effects through precomputed tables, and program
  expansion and merging pause cyclic garbage collection while they build.

### Fixed
- Wake strict-timing input waiters before their deadline and use a bounded
  cooperative precision window, avoiding deadline-time wake-up overhead.
- Stream PROGRAM Stim exports to disk instead of retaining whole-circuit text
  during simulation. Parse native input once without copying ordinary circuits
  into preselection blocks.
- Isolate static compilation in a fresh process so its native allocator memory
  is reclaimed before physical sampling starts.
- Keep generated Stim identity comments ASCII so they do not double the storage
  of otherwise ASCII circuit strings.

## [0.8.0] - 2026-11-10

### Added
- `GetMemoryStats` RPCs and Python `memory_stats()` methods for coordinators and
  JIT controllers. These report library/state counts and retained-readout payload
  bytes, not whole-process memory usage.
- `Gadget.expected_remote_references` retention hints for delayed conditional
  readout consumers. JIT linking and JIT-static simulation populate these from
  known program dependencies.
- `registration_lead_seconds` for staged gadget registration in strict-timing
  JIT-static simulations.
- Opt-in JIT compiler benchmarks, deterministic lattice-surgery fixture
  generation, and the Python `benchmark` extra.

### Changed
- **Breaking:** replaced the JIT controller's `cache_enabled` option with
  `cache_limit_ratio`. The default is 10 entries per registered JIT gadget type.
  The old option is rejected.
- **Breaking:** window coordination now automatically collects completed graph,
  JIT, and frame state unless `forced_gap` or the window coordinator's
  `trace_filepath` is set. Retired gadget IDs still cannot be reused before reset.
- **Breaking:** JIT-controller startup now requires the coordinator's
  `GetMemoryStats` RPC. Custom coordinator implementations must implement it.
- **Breaking (Rust):** `BatchExecuteError` has new variants for cycles, retired
  gadget IDs, and execution failures.
- Reuse immutable JIT error templates and decoder graph preparation while keeping
  mutable solver instances independent. The decoder plugin C ABI is unchanged.
- Bound input-ready window preparation and decoder work separately, with
  cancellation-safe worker admission and lower-latency task scheduling.

### Fixed
- Avoid unused static compilation for `simulate ler --simulator jit-static`
  and avoid copying compiler state into Python batch-worker processes.
- Reuse reset, retired physical qubits in PROGRAM Stim exports instead of
  allocating fresh ancillas for every gadget; live output qubits remain reserved.
- Remap conditional-correction wires in nested programs
- Infer nested PROGRAM wires correctly when their gadget calls use positional syntax.
- Preserve the first background JIT failure
- Preserve active dependencies and retained logical readouts during collection
- Keep input publication progressing independently of pending readout requests
- Report Relay-BP nonconvergence as a backend failure
- Propagate spawned simulator panics to a nonzero CLI exit after flushing tracing
- Normalize Zig compiler target-option spellings for Linux native builds.

## [0.7.0] - 2026-11-09

### Removed
- Removed the unmaintained deq visualizer, Python widgets and renderer, and
  the `render` extra. The window-decoding notebook is now a Markdown tutorial
  chapter with static figures generated using deq 0.6.0. Visualizer protobuf
  definitions and fields are retained so existing files can still be processed.

## [0.6.0] - 2026-11-05

### Changed
- support multiple readouts in a single ASSERT_EQ statement: assert XOR equal
- deqagram now requires Python 3.10 or newer, matching deq.
- deqagram's Python API is now `deqagram.parse(text)`, returning deq's model
  dataclasses, which deqagram now owns and exports (`deqagram.Instruction`,
  `deqagram.DeqFile`, ...). The PyO3 AST classes, `parse_attached`, and
  Python-side spans are removed. deq no longer needs its `deqagram_shim`
  translation layer.
- `deq.circuit.model` is removed. The model classes are now imported from
  `deqagram`.
- deqagram now rejects out-of-domain values at parse time.

### Fixed
- Decorators on `CONDITIONAL` and `VIRTUAL` corrections are no longer silently
  dropped; parsing now warns that they are ignored.

## [0.5.16] - 2026-10-08

### Added
- Optional per-hyperedge `observable_flips` metadata and an `observables`
  capability for black-box decoders, including Python and dynamic-library
  plugins. In this version, only monolithic coordinator supports this capability.

### Changed
- Aligned the `deq-decoder-abi` and reference plugin package versions at `0.3.0`.
- Observable-capable decoders now receive zero-syndrome requests, allowing
  observable-only corrections instead of automatically returning an empty result.
- Optimized JIT compilation with shared type-level maps, fewer waiter tasks,
  and in-place check-set updates.

### Fixed
- Cached reweights can no longer reactivate logical edges deliberately disabled
  for hard decoding when the cache omits its optional local hypergraph copy.

## [0.5.15] - 2026-10-07

### Added
- `huf` now uses a compact active-cluster hypergraph union-find implementation.
  The MWPF-backed union-find heuristic remains available through `mwpf` with
  `cluster_node_limit: 0`.

## [0.5.14] - 2026-10-05

### Fixed
- Radius-zero windows no longer borrow uncommitted neighboring error models.
  Under fully parallel decoding, those models could explain the local syndrome
  using corrections that the window would not commit, suppressing local
  corrections and collapsing final-readout post-selection scores.

## [0.5.13] - 2026-10-04

### Fixed
- Window decoding now retains boundary errors referenced by absolute check-model
  IDs, including when the target check model is created later. Reverse referrals
  are deduplicated across absolute and port-based references and cleared on reset.

## [0.5.12] - 2026-10-02

### Added
- MWPM and MWPF decoder support.

## [0.5.11] - 2026-10-01

### Changed
- Require `paulimer>=0.2.8` and use `FramePropagator.inject_outcome_flip` for measurement-result fault injection.

## [0.5.10] - 2026-09-30

### Fixed
- Race condition in JIT controller when overlapping reset and batch executions

## [0.5.9] - 2026-09-30

### Changed
- Require `paulimer>=0.2.7` for direct measurement-result fault injection.

### Fixed
- Noisy measurement results now propagate through record-controlled Pauli gates,
  including their effects on later measurements and output frames. `deq annotate`
  no longer omits these feedback-induced error effects.

## [0.5.8] - 2026-09-29

### Added
- Forced-gap scoring for frame bits, independent of logical readouts

## [0.5.6] - 2026-09-24

### Added
- Python 3.14t and Python 3.15+ `abi3t` wheels for deq-runtime and deqagram.

## [0.5.5] - 2026-09-24

### Fixed
- Forced-gap scoring returns zero uncertainty for provably impossible alternatives
  under zero/one priors, while rejecting zero-probability baselines.

## [0.5.4] - 2026-09-23

### Added
- Non-Clifford gates and simulation via `--simulator qdk`.
- Adaptive JIT window decoding with a T-injection tutorial.
- `@PRIVATE` gadgets and compositions for internal helpers.

### Changed
- Direct clients must set `CheckModel.error_model_count=0` for error-free models.

## [0.5.2] - 2026-09-22

### Changed
- Support logical-qubit soft information via forced gap method or simple correction
  weight. They support both monolithic and window coordinators and any decoders.
- Require QDK 1.32.

## [0.5.1] - 2026-09-21

### Changed
- `deq annotate` now always retains physical noise under `@SIMULATE_ONLY` while
  emitting canonical `ERROR` and `LOSS` metadata for decoding. Noisy
  measurements receive clean `@DECODE_ONLY` counterparts.
- Black-box decoders now expose capabilities and receive one unified decode
  request. Per-shot edge reweights and structured loss may be supplied together;
  unsupported fields fail explicitly instead of triggering a decoder-side
  fallback.
- Monolithic and window coordinators now apply `Outcomes.modifiers` as
  shot-scoped probability overrides. The `decoder_reweighting` policy controls
  whether overrides use loaded decoder support or an equivalent one-shot graph.
- Preselection consumers now recognize QDK 1.31's `SELECT { ... REQUIRE ... }`
  syntax. Legacy `PREPARE { ... }` input remains accepted for older generated
  Stim files.

## [0.4.2] - 2026-08-03

### Removed
- **Breaking:** remove the `deq annotate --keep-noise` option; its behavior is   
  now the unconditional default.
- **Breaking:** bare physical Pauli targets in `ERROR(p)` statements (e.g.
  `ERROR(0.05) C0 X0`) are no longer valid syntax (previously already rejected by the transpiler).

## [0.4.0] - 2026-07-16

### Added
- Lattice surgery support with joint-port observable finding
- CONDITIONAL keyword in COMPOSE and PROGRAM for efficient logical Pauli feed-forward
- More efficient error model construction with a shared FramePropagator
- Basic loss simulation and decoding
- Python async interface for direct interaction with decoding system
- ABI for integrating decoder binary into deq-runtime
