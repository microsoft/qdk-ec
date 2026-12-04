# deq-runtime

The runtime engine for **deq**, a dynamic and generic quantum error correction decoding
system. This crate hosts the decoders, coordinators, and gRPC services that
execute QEC decoding workloads, and also ships as a Python extension module
(`deq-runtime`) for use from Python.

The high-level Python frontend and tooling live in the companion
[`deq`](https://pypi.org/project/deq/) package.

See the [qdk-ec repository](https://github.com/microsoft/qdk-ec) for
documentation and examples.

## Rust decoder execution

Implement `decoder::DecoderInstance` for a per-graph mutable solver, or implement
`DecoderBackend` and `PreparedSolver` directly. `InstanceBackend` adapts an
instance type to the backend interface. The `Decoder` service validates graphs
and requests; a `DecoderExecutor::Rayon` owns the worker pool and cached solvers.
`DecoderType::create` returns `DynDecoder::Native`; `DynDecoder::Mock` remains a
request-recording test double.

This replaces the Rust `decoder::thread_pooling` module and its backend aliases.
Use `Decoder::with_instance::<T>(config)` for a custom instance type, or
`DecoderType::create_with_executor` to share one executor across hard and gap
decoders. Only the owning configuration sets `parallel` (`0` selects one worker
per logical core); the sharing decoder supplies its backend settings only.
Existing JSON backend options and the plugin C ABI are unchanged.

Loaded graphs retain reusable solvers; caller-owned shared graphs retain
immutable preparation but construct independent solvers for each solve. Unloading
retires a graph without cancelling admitted solves, which cannot repopulate its
cache. Reset waits for workers and returned solvers, including cancelled requests,
before optionally clearing the graph registry and solver cache.
