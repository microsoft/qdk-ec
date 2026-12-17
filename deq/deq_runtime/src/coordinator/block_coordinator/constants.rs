//! The block coordinator's constants.
//!
//! Each says what it controls and what happens when it is set badly. Limits
//! that a program can exceed fail its shot with an error naming the limit;
//! tuning constants affect only speed and memory; encodings must keep their
//! values. The assertions at the end reject, at compile time, values that
//! would otherwise stall or break every shot.

// Configuration defaults, overridable per coordinator.

/// Distinct decoder templates (window shapes) a coordinator accepts by default
/// (`max_templates`). Templates are kept for the coordinator's lifetime.
///
/// Too small: a program with more window shapes fails with "block decoder
/// template limit exceeded". Too large: only lets such programs use more memory.
pub const DEFAULT_MAX_TEMPLATES: usize = 2048;

/// Gadgets live at once by default (`slots`): a brickwall executed two blocks
/// ahead of its measurements keeps about 8 live gadgets per patch of width.
///
/// Too small: the shot fails with "more than N gadgets are live". Too large:
/// more memory, allocated at the first reset, for each slot's measurements
/// (the library's largest gadget type) and task state.
pub const DEFAULT_SLOTS: usize = 1 << 16;

/// Microseconds idle workers and the owner poll before sleeping when each has
/// a CPU of its own (`idle_spin_us` unset); the same value as dedicated
/// decoder pools use.
pub use crate::misc::topology::DEDICATED_IDLE_SPIN_US;

// Limits on accepted programs.

/// Readouts a conditional correction may read back from the newest one, kept
/// in a history whose size also covers the readouts of every live gadget.
///
/// Too small: a program reading an older readout fails with "... is not among
/// the last N readouts". Larger: more memory, one bit and one index per readout.
pub(super) const READOUT_LOOKBACK: usize = 1 << 20;

/// Most readouts a history may hold: 32 GiB of input indices. Larger
/// configurations (`slots` times the largest gadget's readouts) are rejected
/// when the library loads instead of being allocated.
pub(super) const MAX_READOUT_HISTORY: u64 = 1 << 32;

// Tuning: speed only.

/// Planner entries the owner registers before it checks again for
/// measurements and decoder results.
///
/// Any positive value is correct. Larger: a backlog of entries registers
/// sooner, while measurements and decodes wait longer behind it. Zero would
/// stall every shot, so it is rejected at compile time.
pub(super) const ENTRIES_PER_PASS: usize = 8;

/// Most planner entries sent to the owner at once; the planner also sends
/// what it has after each program batch and before loading a new decoding graph.
///
/// Any positive value is correct. Larger: fewer channel operations, while the
/// first entries of a group wait for the planner to plan the rest.
pub(super) const ENTRY_GROUP: usize = 64;

/// Most syndrome tasks of one check type computed together, one gadget per bit
/// of a word: about a block's gadgets of one type in brickwall-like programs
/// some tens of patches wide.
///
/// Together they cost little more than one, but none finishes before all, so
/// larger values trade latency for throughput. At most 16, the widest word;
/// zero or larger values are rejected at compile time.
pub(super) const SYNDROME_BATCH: usize = 16;

/// Recent gadgets whose measurement arrival the diagnostics profile
/// (`DEQ_TRACE_DIAGNOSTICS=1`) remembers.
///
/// Diagnostics only. Too small: readouts depending on older arrivals are
/// silently left out of the profile.
pub(super) const PROFILE_ARRIVALS: usize = 1 << 20;

// Encodings: values the code relies on, not settings.

/// Task kinds: a gadget in slot `s` has tasks `3 * s + SYNDROME`,
/// `3 * s + WINDOW`, and `3 * s + FRAME`. They index per-kind arrays, so they
/// must be 0, 1, and 2.
pub(super) const SYNDROME: usize = 0;
pub(super) const WINDOW: usize = 1;
pub(super) const FRAME: usize = 2;

/// Task `kind` of the gadget in slot (or with ID) `gadget`.
pub(super) const fn task(gadget: usize, kind: usize) -> usize {
    3 * gadget + kind
}

/// The measurement address of a check source without a gadget, which no check
/// reads; never a real address.
pub(super) const NO_SOURCE: usize = usize::MAX;

const _: () = {
    assert!(DEFAULT_MAX_TEMPLATES > 0 && DEFAULT_SLOTS > 0);
    assert!(ENTRIES_PER_PASS > 0 && ENTRY_GROUP > 0);
    assert!(SYNDROME_BATCH > 0 && SYNDROME_BATCH <= 16);
    assert!(PROFILE_ARRIVALS > 0);
    assert!(SYNDROME == 0 && WINDOW == 1 && FRAME == 2);
};
