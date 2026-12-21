# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.9.0] - 2026-12-04

### Added
- `block` coordinator: decodes programs of blocks with memory bounded by the
  gadgets live at once (`slots`), not by the program's length.
- NUMA-local decoder pools (`"pools"`) and an automatic thread plan
  (`deq-runtime-cli thread-plan`).
- Coordinator protocol: `ExecuteBatch`, `DecodeBatch`, and `Readouts.latest_input_gid`.
- Static controller `stream_program`; the static simulator replays `b8` samples
  (`samples_filepath`).
- PROGRAM timing (`@START`, `@DELAY`) and `simulate ler --strict-timing`.
- `@METADATA(key=value, ...)` annotations, preserved in JIT and static artifacts.
- `deq sample --fast-dem`: parallel sampling from a `.deq.jit` program's error
  model, with `--fixed-gauge` and `.gz` output.
- `deq simulate ler --fast-dem` and `deq simulate timing`.
- `deq sample --b8` output and gzip-compressed `.deq.jit` files.

### Added
- Custom loss models can call `LossAnalysisState.conjugate_skip_axis` and
  `apply_skip_entangling_axis` to track lost qubits like the built-in SKIP
  envelope.

### Changed
- **Breaking (Rust API):** decoders run on a shared `DecoderExecutor`;
  `decoder::thread_pooling` is now `decoder::backend`.
- **Breaking:** static libraries put each error model right after its check
  model; recompile them.
- **Breaking:** PROGRAM subprogram interfaces require explicit `INPUT` and
  `OUTPUT` declarations. Omitted declarations mean zero ports; boundary wires
  are no longer inferred. Port order follows declaration order.
- **Breaking:** check plugins receive parser-native values, including `Decimal`.
- The Python parser keeps decorators on corrections and rejects dangling ones.
- Simulators call the controller in process unless `--simulator-use-remote-client`.
- PROGRAM compilation expands a REPEAT body once unless it contains `@START` or `@DELAY`.
- A timed gadget may start before a `CONDITIONAL` correction on its input is
  decided; it must still finish after it.
- Monolithic decoding reuses error-model hashes across shots. In a 100-round
  distance-5 surface-code benchmark, MWPM decoded 1,000 shots ~6× faster.
- The `block` coordinator keys decoder templates by what a window's hypergraph
  depends on: check counts, its own error type and placement, and the
  hyperedges neighbouring error models add, whatever their types. Error models
  of gadgets outside the window, such as its successors' other predecessors,
  committed or not, only open a boundary on the checks their errors touch.
  One period of a random 256-wide merge circuit needs 100 templates instead of
  17,347.
- The Rust `python_binding` feature no longer enables PyO3's deprecated
  `extension-module` feature; maturin builds extension modules without it.
  The runtime now builds and tests with `--all-features`.

### Fixed
- Program Stim export maps `E`/`ELSE_CORRELATED_ERROR` loss targets (`L<q>`)
  through each gadget's qubit map, so correlated loss no longer strikes the
  gadget-local qubit index. Exports without simulated loss (`--detectors` or the
  `none` loss model) drop only those targets, keeping Pauli targets and chain
  probabilities.
- The default `auto` check basis no longer folds dense combinations of
  redundant stabilizer measurements into time-like and output checks.
  Gadgets that measure more checks than the code's independent stabilizers,
  such as high-rate bivariate bicycle codes, could leave checks with dozens of
  measurements, inflating logical error rates and slowing decoding. The
  per-check RREF reduction now runs on every check with input-virtual or
  physical members.
- Loss decoding no longer re-randomizes a lost qubit after every `H`,
  `SQRT_X`, or skipped `CX`/`CY` target. The SKIP envelope now tracks the
  signed Pauli along which the lost qubit's skipped couplings act trivially,
  and adds a continuation generator only before a coupling that disagrees with
  it. Equivalent compilations such as `CX d a` and `H a; CZ d a; H a` now give
  the same envelope, and a check whose ancilla is lost no longer carries
  spurious hook errors on its later data qubits. Measured lost qubits, `SWAP`,
  the trapped-ion residual model, and `PROPAGATE` gates keep the envelope sound
  under this tracking.

### Fixed
- Strict-timing deliveries wake on time.
- PROGRAM Stim exports stream to disk instead of staying in memory.
- `simulate ler --coordinator block` compiles the compact static library, so
  gadgets of one type share a prepared decoder.
- A decoder reset no longer races Rayon-pool solves that returned but had not
  yet cached their solver.

## [0.8.0] - 2026-11-18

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
- The Rust runtime now has no default features. Enable the CLI and optional
  decoder backends explicitly; Python wheels retain their full feature set.
- Compiling and canonicalizing large programs is faster, with
  byte-identical output. Error rows are projected through per-measurement indices,
  Pauli conversions visit only non-identity qubits, flow analysis builds its
  symplectic system sparsely, the Heisenberg walk applies whole instructions,
  `merge` resolves checks and effects through precomputed tables, and program
  expansion and merging pause cyclic garbage collection while they build.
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
- Relay-BP reports nonconvergence as a backend error instead of returning a
  correction. Oversized or malformed decoder graphs are rejected before
  backend construction, including when using thread pooling.
- Avoid unused static compilation for `simulate ler --simulator jit-static`
  and avoid copying compiler state into Python batch-worker processes.
- Reuse reset, retired physical qubits in PROGRAM Stim exports instead of
  allocating fresh ancillas for every gadget; live output qubits remain reserved.
- Remap conditional-correction wires in nested programs
- Infer nested PROGRAM wires correctly when their gadget calls use positional syntax.
- Preserve the first background JIT failure
- Preserve active dependencies and retained logical readouts during collection
- Keep input publication progressing independently of pending readout requests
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
