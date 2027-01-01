# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Rust: `misc::clock::Clock` counts the cycles of a simulated machine for all
  threads that share it, in real time or as a test moves it. It can stand still
  until everything is ready (`Clock::stopped`, `Clock::start`). Replaying samples
  with `samples_filepath` waits for its deliveries on it.
- Rust: `jit::sampler::checks::CheckPlans` finds the checks of a gadget that fire
  from its measurements, and follows the stabilizers of a patch from gadget to
  gadget, for programs that act on checks without a decoder.
- Rust, unstable: the feature `live` has the module `live` for machines that run a
  program which is decided as it runs, at the pace of a clock. `Partition`
  simulates some qubits in one thread, ahead of the clock where the program is
  certain, and hands over qubits to other partitions. `Machine` runs partitions
  on threads of its own, for programs that `await` their outcomes, and
  `LiveDecoder` decodes these with the window coordinator. `Recording` exports a
  run for `deq simulate timing`, to compare decoders on the same work. The example
  `toy_operating_system` and a chapter of the tutorial use them, and in the
  example `live_partitions`, a partition hands a patch over to another one.
  In Python, `deq_runtime.LiveMachine` and `deq_runtime.LiveDecoder` offer the
  same with `await`, unstable as well.
  With this feature, `Clock` reads the processor's time stamp counter on Linux
  on x86, where the system trusts it, and corrects it with `Instant`.
- `deadline` decoder: a deadline for any other decoder. It wraps the decoder
  that its configuration names, as in `{"decoder": "pymatching",
  "decoder_config": {"pools": "auto"}, "deadline_us": 500}`, and returns the
  empty correction if the wrapped decoder takes longer than `deadline_us`,
  counted from the call and including the wait for a free solver. The search
  goes on in the background on its own worker. `forced_gap` cannot be used with
  this decoder.
- `ParityFactor.gave_up`: a decoder may say that it stopped without a
  correction. Every coordinator then goes on as if the window had no errors and
  reports its gadgets in the new field `Readouts.uncorrected`. A later window
  that cannot explain the checks left behind is uncorrected, too, and does not
  fail the shot. `deq simulate ler` and `deq simulate timing` count the shots
  with uncorrected gadgets. In Rust, literals of `ParityFactor` and `Readouts`
  now need `..Default::default()`, or `ParityFactor::from(hyperedges)`, and
  `MockDecoderState::custom_responses` holds results.
- `prebuild` for decoder `pools`, for each or next to `"pools": "auto"`: every
  worker builds its solver when a graph is loaded, so that no later request
  waits for one. Other requests are served meanwhile. `Decoder::solvers_built`
  counts the solvers.
- `@CLIFFORD_PROXY` on a gadget with `T` or other ±π/4 rotations keeps the checks
  that hold only for the exact angle, such as those of magic-state cultivation.
  The JIT sampler draws the exact outcomes of these rotations, and DEQ verifies
  the gadget's ACTION, if it has one; see the non-Clifford tutorial chapter.
- `deq sample --simulator jit`, `deq simulate ler --fast-dem` and
  `deq_runtime.sample_jit` sample qubit loss. `--loss-b8` (`loss_output`) writes
  which measurements were lost, and `deq simulate timing --loss-b8` decodes them
  as lost. Writing samples of a program that can lose qubits to a file needs it,
  and so does decoding them. Which measurements are lost is exact; the other
  outcomes follow the loss's Pauli envelope, an approximation.
- Custom Python samplers may return a pair `(measurements, loss_mask)` of packed
  `bytes` from `sample()`.
- `JitSamplerSession`, in Python and Rust, samples a program one gadget at a time,
  so that later gadgets can depend on earlier measurements. `apply` returns an
  `AppliedGadget` with the measurements and the logical readouts without errors,
  to score a decoder that runs live. `apply(readouts=...)` assumes values for them.
- `deq_runtime.sample_survivors` counts the attempts of a post-selected gadget
  that pass every finished check, by their logical flips and the flipped checks
  of its output.

### Changed
- The JIT sampler computes a gadget on packed words, 64 measurements at a time.
  The samples of a seed and a `.deq.jit` library are those of 0.9.2, except where
  qubits are lost and for gadgets with `@CLIFFORD_PROXY`. The latter need a
  `deq-runtime` newer than 0.9.2, which ignores the rotations without an error. A
  program that connects a port to an input of another port type is rejected.
- `deq simulate ler --fast-dem` samples the losses of a program. It used to ignore
  them.
- Compiling large syndrome-extraction gadgets is much faster: each check is
  reduced only against the checks that it is connected to through shared
  measurements. Some checks get lighter.

### Fixed
- `COMPOSE` rewrites the `co` links between exclusive errors. They kept the error
  numbers of the original gadgets, so that the JIT sampler drew the errors of a
  `PAULI_CHANNEL` or a correlated chain in a composed gadget as alternatives of
  unrelated ones, or rejected the library.
- The JIT sampler gives a logical readout that the checks determine its only
  possible value. Without an `ASSERT_EQ` for it, sampling failed at random.
- The `monolithic` and `window` coordinators replace lost measurements with other
  random bits in every shot. Shots that one process decoded with the same seed all
  had the same bits, and so did the batches of `deq simulate ler` if
  `loss_random_imputation_seed` was configured. The bits now depend only on this seed,
  whose default is 0 instead of a random one, and on the number of the shot, the
  gadget and the measurement. Gadgets of different programs have different bits, once
  the programs differ. The new field `Outcomes.shot` has the number, which the
  simulators and `split_sample` set; coordinators count shots without one. Clients
  that run in parallel with one seed should number their shots or use different seeds.
  `deq simulate ler` without `--seed` draws one seed for errors and these bits.

## [0.9.2] - 2026-12-27

### Added
- `pymatching` decoder: PyMatching's sparse-blossom minimum-weight perfect
  matching on the same graph as `mwpm` (degree-one and degree-two errors; other
  hyperedges are dropped), built from vendored source by the `pymatching`
  Cargo feature. The feature is a no-op on Windows ARM64, where Stim's C++ does
  not build; `deq_runtime.HAS_PYMATCHING` reports whether a build includes it.

## [0.9.1] - 2026-12-24

### Changed
- `block` coordinator decoders without `pools` or `parallel` default to
  `"pools": "auto"` only on Linux; elsewhere they use the default `parallel`
  Rayon pool instead of failing to start. Decoder `pools` off Linux are
  rejected as an invalid server configuration, raised as `ValueError` by
  `deq.runtime.Runtime`, suggesting `parallel`.

### Fixed
- `deq transpile`, `deq sample` and `deq simulate` with the default `--jobs` no
  longer fail on Windows hosts with more than 63 logical CPUs: GADGET types are
  built by at most one worker per gadget, and at most 61 on Windows.
- `deq logical-action` reports input that cannot be loaded, such as duplicate
  definitions across files or a missing input or imported file, without a
  traceback and exits with status 1, as it now also does for no files and
  invalid Mako arguments.
- Tutorial tools run on Windows: `generate_large_jit.py` uses the platform's
  process start method, and the post-selection runner locks its files with
  `msvcrt` there. Its tests skip only the CPU-pinned decoder pools, which
  require Linux.

## [0.9.0] - 2026-12-24

### Added
- Custom loss models can call `LossAnalysisState.conjugate_skip_axis` and
  `apply_skip_entangling_axis` to track lost qubits like the built-in SKIP
  envelope.
- `@METADATA(key=value, ...)` attaches JSON-like data to definitions, ports,
  measurements, records and PROGRAM calls, preserved in `.deq.jit` and
  `.deq.bin` for custom tools and coordinators. Regular `@METADATA` rejects the
  compiler-owned keys `loss_strategy`, `private_gadgets` and `co`;
  `@METADATA_OVERRIDE` replaces them deliberately.
- PROGRAM timing: `@START(at=, duration=)` and `@DELAY(seconds)` on PROGRAM
  calls and REPEAT blocks give each gadget an exact whole-nanosecond schedule,
  exported as Stim `#!delay` directives. Gadget metadata keys `timing` and
  `assertions` are reserved for `@START`/`@DELAY` and `ASSERT_EQ`.
- `deq simulate ler --strict-timing` delivers each gadget's measurements at its
  scheduled deadline, with `--registration-lead-seconds` and `--trace`. The
  static simulator also accepts `registration_lead_seconds`.
- Coordinator `ExecuteBatch` and streaming `DecodeBatch` RPCs, and
  `Readouts.latest_input_gid`: the numeric maximum input gadget ID (0 when
  unknown), a latency reference only when gadget IDs increase chronologically.
- Rust library users can serve their own coordinator through
  `DynCoordinator::Custom`; see the custom-coordinator tutorial chapter.
- NUMA-local pinned decoder pools (`"pools"`, Linux only; `"auto"` follows the
  host topology) and `deq-runtime-cli thread-plan`. Gap decoders share the hard
  decoder's executor, so they and `deq simulate ler --gap-decoder-config`
  reject `pools`.
- The static controller executes and decodes a static program incrementally;
  `stream_program` rereads it from disk (plain or gzip) every shot. Compact
  static export (`static_jit_compile_compact`, `static_jit_compiler(lib,
  compact=True)`) shares check- and error-model types.
- `block` coordinator for programs of decoding blocks: memory is bounded by the
  gadgets live at once (`slots`), not by program length, and its decoders
  default to `"pools": "auto"`. It supports neither loss nor forced gaps,
  rejects the JIT controller and readout histories above 2^32 readouts, and
  stops its shot at server shutdown instead of resetting. `deq simulate ler
  --coordinator block` compiles compact libraries.
- Offline replay: the static and JIT-static simulators decode `b8` samples
  (`samples_filepath`) on the program's schedule, with `warmup_shots`,
  `latency_series` and summaries. Static replay keeps decoded readouts in a
  bounded disk-backed store, also on Windows; a readout too far ahead fails
  its shot. `deq simulate timing JIT SAMPLES` decodes exactly a sample file's
  shots, and `deq simulate ler --fast-dem` samples each batch with the
  fast-DEM sampler (`--fixed-gauge` for programs whose Pauli corrections are
  left to post-processing). Python samplers may return packed `bytes` shots.
- Rhai assertion scripts may define `is_logical_error(shot, readouts)`, which
  skips unpacking measurements; `deq simulate ler --fast-dem` emits it. When
  both forms are defined, the three-argument one wins.
- `DEQ_TRACE_MODE=latency` records shot and window latency traces losslessly
  on one monotonic clock, with opt-in sampled worker diagnostics
  (`DEQ_TRACE_DIAGNOSTICS=1`) and a `DEQ_TRACE_MAX_BYTES` limit. Trace writer
  failures are reported, and traces are flushed before exit.
- Opt-in Criterion benchmark of the JIT compiler (unstable `bench-internals`
  feature) on deterministic lattice-surgery fixtures, generated on demand.
- Decoder-performance tutorial chapter and study tools: latency and
  logical-error-rate sweeps, large-program generation, and block-coordinator
  real-time studies. The `benchmark` extra installs their dependencies.
- DEQ syntax for logical contracts: `GADGET` and `COMPOSE` definitions accept an
  optional trailing `} ACTION { ... }` block, `READOUT AUTO` requests an inferred
  readout, and `READOUT _ [FLIP]` declares a constant readout. deqagram parses and
  round-trips them, the VS Code and Emacs modes highlight them, and noise
  injection leaves ACTION blocks unchanged.
- The compiler honours `GADGET` and `COMPOSE` ACTION contracts: it keeps the
  physical measurements and checks, synthesizes the logical frame rows (and
  `READOUT AUTO` equations) that make the circuit implement the declared
  Clifford channel, including signed preparations, readout correlations and
  `PRESELECT`, and rejects the definition when no choice does. Explicit
  `PROPAGATE` rows constrain the synthesis. ACTION qubits not declared as
  `INPUT` are unspecified and must be reset before use; the physical circuit is
  audited in its simulation view too when its gates or resolved `PRESELECT`
  choices differ from the decode view. A `COMPOSE` ACTION inlines its children
  (whose own ACTIONs are still checked) and keeps the merged checks, readouts
  and metadata. `deq annotate` retains contracts and prints the
  resolved readout and frame equations.
  `build_jit_program` and program-only export skip ACTION analysis.
- `deq logical-action` preserves validated authored actions or infers copy-paste
  ACTION circuits for each selected GADGET or COMPOSE, without changing the
  compiled frame convention.
- Tutorial: an "Inspecting and Inferring Logical Actions" chapter, an ACTION
  section in the language basics, and ACTION contracts on the tutorial and
  Beryllium examples. The decoder-performance lattice-surgery gadgets declare
  ACTION contracts instead of compose-level `CONDITIONAL` corrections, so their
  frame equations change; regenerate saved samples and compiled templates.
- `deq.misc` holds the MSB-first bit-vector helpers (`pack_bits`, `unpack_bits`,
  `split_bit_vector`, `hex_to_bits`, `parse_bits`, `bits_to_hex`, `bits_to_str`);
  `deq.cli.util` still re-exports the four it previously defined. They reject
  values other than zero/one and negative widths.
- `deq.cli.util.load_deq_files` and `deq.circuit.parser.DefinitionIndex` share
  `.deq` loading (Mako, import deduplication) and definition lookup across commands.
- `deq.sampler` compiles Stim-format circuits with the QDK or optional Stim
  backend and returns `ShotSample`s whose `loss_mask` flags lost measurements.
  `deq.misc.split_sample` and `deq.runtime.Sampler.split_sample` build
  per-gadget decoder requests that keep both outcome and loss bits.
- JIT sampler: `deq sample --simulator jit` (`deq.sampler.JitCompiledSampler`,
  `deq_runtime.sample_jit`, `deq-runtime-cli sample-jit`) samples a `.deq.jit`
  program's error model without a circuit, streaming, with output independent
  of the thread count (`threads=0` uses Rayon's default) and without timer
  polling between gadgets. Error rows linked by `co` are sampled as exclusive
  alternatives, matching Stim's correlated channels in a statistical test.
  `--fixed-gauge` zeroes free bits; `--b8 PATH[.gz]` writes Stim `b8` samples
  with any simulator. `JitCompiledSampler` (`Simulator.jit`) returns
  `ShotSample`s like the QDK and Stim backends; `sample_to_file` streams shots
  to a `b8` file instead.
  `deq sample --fast-dem` is a deprecated alias that prints a warning on stderr
  and cannot be combined with another `--simulator`; `deq simulate ler
  --fast-dem` is unchanged.
- `deq interpret` accepts a loss mask, as a second measurement field or
  `--loss-mask`, and prints `?` for checks and readouts that depend on a lost
  measurement.
- A Windows ARM64 `deq-runtime` wheel, built without Stim, whose simulators
  sample circuits with QDK. `deq_runtime.HAS_STIM` reports whether a build
  includes Stim, and `deq_runtime.builtin_sampler(name)` returns an embedded
  sampler adapter, such as `qdk_sampler`, whose `lower_for_qdk` both QDK
  samplers share.

### Changed
- Monolithic decoding reuses error-model hashes across shots. In a 100-round
  distance-5 surface-code benchmark, MWPM decoded 1,000 shots ~6× faster.
- The `block` coordinator keys decoder templates by what a window's hypergraph
  depends on: check counts, its own error type and placement, and the
  hyperedges neighbouring error models add, whatever their types. Error models
  of gadgets outside the window, such as its successors' other predecessors,
  committed or not, only open a boundary on the checks their errors touch.
  One period of a random 256-wide merge circuit needs 100 templates instead of
  17,347.
- **Breaking:** static programs need non-zero instruction IDs, with gadget IDs
  in program order, and static libraries must be in execution order (gadget,
  check model, error model); recompile `.deq.bin` files.
- **Breaking:** strict timing requires whole-nanosecond `#!delay` values that
  agree with PROGRAM timing, or, without it, JIT-static delay batches that end
  on gadget boundaries; regenerate such Stim files with `deq transpile`.
- **Breaking:** the static and JIT-static simulators fail a shot whose
  measurement count differs from the program's instead of slicing or ignoring
  measurements; sample from the program's own circuit.
- **Breaking:** decorator numbers reach check plugins and `deqagram.parse` as
  exact `Decimal`s, and values may also be booleans, null, arrays or objects;
  convert them where a plugin needs `int` or `float`.
- **Breaking:** `deqagram.parse` rejects dangling decorators instead of
  warning, and keeps decorators on corrections; remove decorators that annotate
  nothing.
- **Breaking:** `deq sample` defaults to the QDK simulator, and Stim is no
  longer a dependency of `deq`; install `deq[stim]` for `--simulator stim` and
  Stim-based tests. For `.deq` input, QDK applies the compiled loss model's gate
  policies, as `deq simulate ler` does. Shots with lost measurements print a
  second hex field, the loss mask; `--b8` rejects them, and a `SELECT`
  requirement on a lost measurement is not satisfied.
- **Breaking:** `grpcio` and `grpcio-tools` are no longer installed with
  `deq`; install `deq[grpc]` for the generated gRPC client stubs
  (`deq.proto.*_pb2_grpc`) or to regenerate the stubs. The wheel still ships
  the stubs, and the rest of deq does not import `grpc`. Neither package has
  Windows ARM64 wheels, so `pip install deq` there now uses only prebuilt
  wheels instead of compiling them.
- **Breaking:** QDK is the default circuit sampler of `deq simulate ler`'s
  static and jit-static simulators (`"circuit_sampler": {"type": "qdk", ...}`,
  with optional `batch_size`, `loss_config` and `simulation_type`) and of
  `deq.runtime.Sampler`, so seeded runs draw different shots, and `LOSS_ERROR`
  is sampled with the loss model's gate policies. `--sampler stim`,
  `"circuit_sampler": {"type": "stim"}`, or
  `simulator="stim"` restore Stim.
- **Breaking:** replace `@REPROPAGATE` with a
  [COMPOSE ACTION contract](documents/tutorial/chapters/compose-repropagate.md#migrating-from-repropagate).
  The compiler rejects `@REPROPAGATE` with a migration hint.
- **Breaking (Rust API):** deqagram's `DecoratorValue::Int` and `Float` are now
  `Decimal(String)`, alongside JSON-like variants, and `CodeDefinition`
  stabilizers carry decorators; parse the spelling where a number is needed.
- **Breaking (Rust API):** `decoder::thread_pooling` is replaced by
  `decoder::backend` and `decoder::executor`; decoders run on a shared Rayon
  executor where hard and gap decoders can share workers.
- **Breaking (Rust API):** custom coordinators must implement `execute_batch`
  and `decode_batch` (delegate to `execute_each`/`decode_each`) and unblock
  pending decodes on `Reset`, which server shutdown now sends instead of the
  removed `DynCoordinator::cancel_pending`.
- **Breaking (Rust API):** `DelayBatch.delay_seconds: f64` is now
  `delay_ns: u64`; convert seconds to whole nanoseconds.
- **Breaking (Rust API):** `StaticSimulatorConfig` and
  `JitStaticSimulatorConfig` gain public fields; set them in struct literals.
  JSON configurations are unaffected.
- **Breaking (Rust API):** deqagram's `GadgetDefinition` and `ComposeDefinition`
  gain `action`, and `ReadoutStatement` gains `auto`; set them in struct literals.
  `ACTION` is reserved in definition bodies.
- **Breaking (Rust API):** `StaticController::library` is an
  `Arc<bin::Library>`, and `StimSampler::new` panics on an invalid circuit
  instead of the first sample; validate circuits before constructing it.
- **Breaking (Rust API):** the `simulator` feature no longer enables Stim;
  enable `stim` for `StimSampler`, the preselect simulator and sampler, and
  Stim circuit sampling. `load_stim_circuit` is replaced by `load_circuit`.
  The new `python_wheel` feature holds the wheel's features; since maturin's
  `--features` replaces them, build with `--features python_wheel,stim`.
- Simulators call the controller in process unless
  `--simulator-use-remote-client` is given.
- Static strict-timing latency is measured from the last delivery deadline
  instead of the last RPC; gadgets without measurements are not delayed.
- `deq simulate ler` compiles static libraries in a spawned process, and
  compiles the compact library for strict-timing static simulation.
- The JIT controller reads only the types from its library file, which may be
  gzip-compressed.
- Compiled programs store their `ASSERT_EQ` parities in gadget metadata
  `assertions`, and `transpile_program` embeds them in its Stim circuit.
- PROGRAM Stim exports stream to disk instead of building the whole text;
  `iter_program_stim` streams it, and `export_program_stim` still returns a
  string. Simulation with a supplied Stim circuit skips the export.
- The Rust `python_binding` feature no longer enables PyO3's deprecated
  `extension-module` feature; maturin builds extension modules without it.
  The runtime now builds and tests with `--all-features`.
- The transpiler's circuit modules moved into `deq.transpiler.circuits`:
  `stim_constants` is now `circuits.metadata`, `circuit_lowering` is
  `circuits.lowering`, and `fault_propagation` is `circuits.faults`.
- The transpiler no longer imports Stim at runtime: gate metadata, ideal
  `H`/`S`/`CX`/`M`/`R` decompositions, and measurement counts come from a
  built-in gate registry synchronized with Stim 1.16.0, including for
  `deq transpile --detectors`. `ThirdPartyNotices.txt`, shipped as a license
  file, attributes the Stim-derived tables.
  Annotated `CODE` blocks may list different, equally valid destabilizers.
- Require `paulimer>=0.2.11`, whose `Circuit` and `action_of` the transpiler
  uses to compute gadget actions and lower circuits.

### Fixed
- COMPOSE inlining gives each sub-gadget application fresh scratch ancillas
  instead of reusing ids freed by earlier applications, so an unreset ancilla
  no longer inherits another gadget's state in COMPOSE ACTION analysis,
  annotation or exported physical circuits. Exported programs that repeat
  composed rounds use more physical qubits (234 → 450 in the d=5 decoder-performance
  ladder); the decoder library is unchanged.
- The compiler rejects INPUT or OUTPUT ports with repeated or negative physical
  qubit labels, matching ACTION inference.
- `CODE` validation rejects a stabilizer or logical operator that repeats a
  qubit index outside `I` terms, or uses a negative one. Validation multiplied
  repeated terms while compilation kept only the last, so `LOGICAL X0*Z0 Z0`
  compiled silently with both logicals equal to `Z0`. An `I` term no longer
  clears an earlier Pauli on its qubit: `LOGICAL X0*I0 Z0` compiles as `X0`
  instead of dropping the logical X.
- Constant readouts are tagged `READOUT _` and `READOUT _ FLIP` instead of
  `READOUT` and `READOUT  FLIP`. Annotation prints a composed constant readout
  as `READOUT _` instead of an unparsable `READOUT`, and propagation comments
  no longer repeat a `FLIP` already on the READOUT line.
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
- A decoder reset no longer races Rayon-pool solves that returned but had not
  yet cached their solver.
- Strict-timing deliveries wake on time: async waits wake up to 500 µs early
  and yield until the deadline instead of waking at it and arriving late.
- Simulator initialization and reset failures exit with a nonzero status.
- Check discovery and logical-correction analysis apply the sign of `M !q` and
  `MPAD 1` to later `rec[-k]` feedback, as Stim does; they previously fed back
  the unsigned outcome. Feedback without a preceding measurement raises
  `ValueError` instead of an `IndexError` or reading an unrelated outcome.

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

### Changed
- **Breaking:** PROGRAM subprogram interfaces require explicit `INPUT` and
  `OUTPUT` declarations. Omitted declarations mean zero ports; boundary wires
  are no longer inferred. Port order follows declaration order.
- **Breaking:** replaced the JIT controller's `cache_enabled` option with
  `cache_limit_ratio`. The default is 10 entries per registered JIT gadget type.
  The old option is rejected.
- **Breaking:** window coordination now automatically collects completed graph,
  JIT, and frame state, keeping live dependencies and hinted readouts, unless
  `forced_gap` or the window coordinator's `trace_filepath` is set. Retired
  gadget IDs still cannot be reused before reset.
- **Breaking:** JIT-controller startup now requires the coordinator's
  `GetMemoryStats` RPC. Custom coordinator implementations must implement it.
- **Breaking (Rust API):** `BatchExecuteError` has new variants for cycles,
  retired gadget IDs, and execution failures.
- The Rust runtime now has no default features. Enable the CLI and optional
  decoder backends explicitly; Python wheels retain their full feature set.
- Compiling and canonicalizing large programs is faster, with
  byte-identical output. Error rows are projected through per-measurement indices,
  Pauli conversions visit only non-identity qubits, flow analysis builds its
  symplectic system sparsely, the Heisenberg walk applies whole instructions,
  `merge` resolves checks and effects through precomputed tables, and program
  expansion and merging pause cyclic garbage collection while they build.
- Simulation avoids redundant compilation and process copies.
- JIT error templates and decoder graph preparation are reused while mutable
  solver instances stay independent. The decoder plugin C ABI is unchanged.
- Window decoding bounds input-ready window preparation and decoder work
  separately, with cancellation-safe worker admission.
- PROGRAM Stim exports reuse reset, retired physical qubits instead of
  allocating fresh ancillas for every gadget; live output qubits stay reserved.

### Fixed
- Relay-BP reports nonconvergence as a backend error instead of returning a
  correction. Oversized or malformed decoder graphs are rejected before
  backend construction, including when using thread pooling.
- Conditional-correction wires are remapped in nested programs, and nested
  PROGRAM calls using positional syntax keep their wiring.
- The JIT controller records background failures, such as error-model
  attachment, and reports the first one.
- JIT-static simulation publishes inputs on a connection separate from pending
  readout requests, so those requests cannot block it.
- Spawned simulator panics give a nonzero CLI exit after tracing is flushed.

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
