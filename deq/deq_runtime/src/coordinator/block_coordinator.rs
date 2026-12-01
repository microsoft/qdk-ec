//! Bounded dataflow decoding of programs whose gadgets are blocks.
//!
//! Each gadget is a block: its check models read only gadgets executed before
//! it, and its errors touch only its own checks and those of later gadgets,
//! typically the next block on each output port. A library load provides the
//! types. Each reset starts a shot whose program arrives through
//! `ExecuteBatch`, and each gadget's measurements through `Decode` or
//! `DecodeBatch`, whose response carries the gadget's readouts once its frame
//! finishes. `ExecuteBatch` never waits: a client executes the program shortly
//! before its measurements, so the program's length does not matter, and a
//! program running further ahead of decoding than the rings hold fails the
//! shot.
//!
//! Each gadget's window decodes the checks its errors touch: its own block and
//! the later blocks they reach. It commits only the gadget's own errors.
//! Errors of later gadgets touching those checks are projected onto the
//! window, ignoring their checks outside it; earlier gadgets' corrections are
//! immutable dependencies. A window is planned as soon as its checks and every
//! error touching them have arrived (see [`stream`]), so the client's lead in
//! executing the program, not a fixed lookahead, determines how early it is
//! ready. Frames are published only after every input frame and owned
//! correction exists.
//!
//! This is a general coordinator with a narrower contract, not a tool for one
//! program: any client following the protocol may drive it, including the
//! static controller or a remote client. It rejects programs outside the block
//! model instead of falling back, and its types are immutable, so it cannot
//! serve the JIT controller, which loads and unloads generated types and
//! attaches terminal error models. Its window policy differs from the window
//! coordinator's; qualify logical accuracy separately.

use crate::bin;
use crate::coordinator::{self, coordinator_server::Coordinator};
use crate::decoder::DynDecoder;
use serde::{Deserialize, Serialize};
use std::sync::{Arc, Mutex};
#[cfg(feature = "cli")]
use structdoc::StructDoc;
use tonic::{Request, Response, Status};

mod executor;
mod frame;
mod plan;
mod runtime;
mod stream;
mod tasks;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[cfg_attr(feature = "cli", derive(StructDoc))]
pub struct BlockCoordinatorConfig {
    /// CPU workers for syndrome, window and frame computation; 0 selects the
    /// topology plan's frontend size (see `deq-runtime-cli thread-plan`).
    pub worker_threads: usize,
    /// CPUs for those workers, the dataflow owner, and the planner: `"auto"`
    /// (the topology plan's frontend CPUs), `"inherit"` (the creating thread's
    /// affinity), or a CPU list such as `"0-7"`. With at least two more CPUs
    /// than workers and owner, the planner gets the remainder.
    pub cpus: String,
    /// Microseconds idle workers and the dataflow owner poll for work before
    /// sleeping, as decoder pools' `idle_spin_us` (0 sleeps at once). Polling
    /// avoids OS wakeup and CPU idle-state exit latency but uses the CPU.
    /// Unset polls for [`DEDICATED_IDLE_SPIN_US`] when pinned to enough CPUs
    /// for every worker and the owner, and sleeps at once otherwise.
    pub idle_spin_us: Option<u64>,
    /// Reject programs exceeding this number of distinct decoder templates.
    pub max_templates: usize,
