//! CPU workers for block dataflow tasks.
//!
//! Parked workers sleep between tasks; each wakeup then pays the OS scheduler
//! and the CPU's idle-state exit latency, which can approach a millisecond on
//! desktop processors. Spinning workers poll a shared queue on dedicated CPUs
//! instead, trading those CPUs' idle time for a bounded task handoff.
