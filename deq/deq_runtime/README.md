# deq-runtime

The runtime engine for **deq**, a dynamic and generic quantum error correction decoding
system. This crate hosts the decoders, coordinators, and gRPC services that
execute QEC decoding workloads, and also ships as a Python extension module
(`deq-runtime`) for use from Python.

The high-level Python frontend and tooling live in the companion
[`deq`](https://pypi.org/project/deq/) package.

See the [qdk-ec repository](https://github.com/microsoft/qdk-ec) for
documentation and examples.

## Latency traces

With the `cli` feature, `deq-runtime-cli server --trace timing.pb` records
performance traces. Set `DEQ_TRACE_MODE=latency` to record required shot and
window timing through a bounded, lossless writer using one monotonic clock,
rather than the best-effort general span collector. A full queue applies
backpressure, so compare instrumented runs with uninstrumented runs.

In latency mode, `DEQ_TRACE_DIAGNOSTICS=1` adds worker and sampled wake-to-poll
diagnostics. `DEQ_TRACE_WORKER_SAMPLE_RATE` selects every Nth worker job
(a positive integer, default 1). Keep diagnostic runs short.
`DEQ_TRACE_MAX_BYTES` optionally limits each trace
file; exceeding the limit is an error, not a successful truncated trace.
The default trace mode is `full`, and diagnostics are off by default.
