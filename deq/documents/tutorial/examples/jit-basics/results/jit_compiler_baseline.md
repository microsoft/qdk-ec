# JIT compiler benchmark baseline

Recorded: 2026-12-02T21:00:31.175508+00:00
Base revision: `5436fd463c7131d20d91e0dc16ff12de18b96f6b`; dirty working tree: `True`.
Raw samples and run provenance remain in the local Criterion output; only this summary belongs in git.

- CPU: Intel(R) Core(TM) Ultra 9 285K; available logical CPUs: 24.
- Rust: `rustc 1.96.0 (ac68faa20 2026-05-25)`.
- Flags: `-C target-cpu=native`; compiler worker threads: 24.
- Cache ratio: 10; registered JIT gadget types: 22.
- Error-template LRU capacity: 220 entries (enabled), 0 (disabled).
- Profile: optimized Cargo bench; workspace release LTO and codegen settings unchanged.

## Scope

Shared JIT compilation, deferred error resolution, and incremental collection only.

**Excluded:** Fixture loading, library registration, input cloning, dependency-channel setup, controller, coordinator, decoder, simulation, and intentional sleeps.

Every iteration starts with a fresh compiler. Cache-enabled runs start with an empty
error-template cache and reuse templates within that program; cache-disabled runs rebuild
those templates instead. Input-check-map and terminal-error-model caches remain enabled in
both modes. There is no retained warmup pass. Every completed iteration checks gadget,
check, and error-model counts and requires the final JIT live-state count to be zero.
Completed rows are means from at least ten Criterion samples. A timeout row is only a
lower bound from an interrupted run, not a measured mean or confidence interval.

## Results

| Workload | Error-template cache | Full-program mean / bound (s) | Mean / epoch or bound (ms) | Upper confidence bound / epoch (ms) | Budget |
|---|---|---:|---:|---:|---|
| d7_w4_l2 | enabled | 0.013115 | 1.639 | 1.695 | PASS |
| d7_w4_l2 | disabled | 0.051688 | 6.461 | 6.569 | Control; not gated |
| d7_w200_l100 | enabled | 5.215931 | 17.271 | 17.365 | PASS |
| d7_w200_l100 | disabled | 121.833780 | 403.423 | 404.527 | Control; not gated |

## Performance requirement

The upper confidence bound (at least 95%) for mean full-program compilation time,
divided by its number of d-round epochs, must not exceed **390 ms**. In particular,
The whole-program budget is the fixture's recorded epoch count multiplied by 390 ms.
The budget applies to cache-enabled operation; the disabled cache is an experimental control.
This is a JIT throughput requirement, not a
claim about per-epoch worst-case latency or an end-to-end decoder guarantee.

Measurements are host-dependent. Run without competing decoder studies or builds.
Criterion's own comparisons detect smaller changes; this absolute gate enforces the workload budget.
See [reproduction instructions](../README.md).
