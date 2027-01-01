//! Machines that run a program which is decided as it runs, at the pace of a clock.
//!
//! **Unstable:** this module needs the `live` feature, and its API may change in any release.
//!
//! A [`GadgetLibrary`] holds compiled gadgets, how long each of them takes, and when its outcomes are there. A [`Partition`]
//! simulates [`Operation`]s on its qubits in one thread, and holds their outcomes back until hardware would have delivered them.
//!
//! A [`Machine`] runs partitions on threads of its own, for programs on any other threads that `await` their outcomes. Programs
//! that decide within microseconds run on the thread of their partition instead. A [`LiveDecoder`] passes outcomes to a decoding
//! system in the same process. A [`Recording`] keeps them, so that a decoding system can have exactly the same work again.
//!
//! The chapter "A program that decides as it runs" of the tutorial and the example `toy_operating_system` show all of it.
//!
//! # What is certain
//!
//! An operation cannot be withdrawn. A partition therefore samples it as soon as it can, maybe long before its first cycle, and
//! so gains time for cycles that take longer. A program that knows that a patch has to wait for some cycles should ask for all of
//! this idling at once.
//!
//! # What is late
//!
//! The clock never stops. Outcomes that are sampled after their cycle arrive as soon as they can, and [`Delivery::late`] has the
//! delay. If a program begins an operation later than the patches in its input ports are free, they have to wait: they idle in the
//! gadgets of [`GadgetLibrary::idle_with`], or else [`Placed::gap`] counts the cycles.
//!
//! # Several partitions
//!
//! Partitions run at the same time on threads of their own, without a common one that would limit their number. A program that
//! needs qubits of two partitions in an operation first hands one of them over. The order in which partitions have a qubit is
//! known to all of them, but not when. So the partition that needs a qubit keeps its others alive cycle by cycle, and asks before
//! each cycle whether the qubit has arrived: see [`Partition::reach`], [`Partition::hand_over`] and [`Partition::arrival`], and the
//! example `live_partitions`.
//!
//! What is decided in a cycle counts from the next one on at the earliest, in all partitions alike, and each partition says up to
//! which cycle it has decided. This has two consequences:
//!
//! - The program does the same, whichever thread is faster. A partition that asks about cycle `c` gets its answer once the other one
//!   has decided up to `c`, and nothing that this one does later can change it.
//! - Partitions cannot block each other. Who asks about cycle `c` has to decide up to `c` first, and waits only for a partition that
//!   has not. So there is no circle, and the partition that has decided least never waits. Nobody waits for room either, as a qubit
//!   is on its way once at most. While a partition waits, others may need a patch from it. So it has to go on with both
//!   [`Partition::turn`] and [`Partition::receive`]: idle gadgets are not sampled any more if nobody receives those before them.
//!
//! # What it costs
//!
//! A general engine does more work for each operation than one that is written for a single program. In a comparison with such an
//! engine, both ran the same program in real time: 50 partitions, each with a logical qubit and a patch for its magic states at
//! distance 15, cycles of a microsecond, and an isolated CPU for the thread of every partition.
//!
//! - The threads that simulate were busy for 39.9% of the time instead of 36.0%, which is 10.8% more. Most of it is spent on
//!   delivering outcomes and around the sampler.
//! - 0.11% of the operations were sampled late instead of 0.09%.
//!
//! # What outcomes depend on
//!
//! On the seed of the library, the number of qubits of the machine, the operations on every qubit in their order, and the values
//! stated for logical readouts. They do not depend on threads, partitions or time.

mod decoder;
mod exchange;
#[cfg(test)]
#[path = "../tests/unit/live_fixture.rs"]
mod fixture;
mod library;
mod machine;
mod operation;
mod outcomes;
mod partition;
#[cfg(all(feature = "python_binding", feature = "cli"))]
pub(crate) mod python;
mod recording;
mod work;

pub use crate::jit::sampler::ports::Patch;
pub use decoder::LiveDecoder;
pub use library::{GadgetId, GadgetLibrary};
pub use machine::{Machine, MachineOptions, Pending, Statistics, Tester};
pub use operation::{Operation, Placed, Qubit};
pub use outcomes::{Idling, Outcomes};
pub use partition::{Layout, Partition};
pub use recording::{RecordedRun, Recording};
pub use work::{Delivery, Observer, Received};

use crate::jit::sampler::JitSampleError;
use crate::misc::clock::Cycle;
use std::fmt;

/// Why a machine refuses something, or cannot go on.
#[derive(Debug)]
#[non_exhaustive]
pub enum LiveError {
    /// The request can never work.
    Invalid(String),
    /// The sampler refuses the library, or values stated for logical readouts that contradict each other.
    Sampler(JitSampleError),
    /// A qubit has no patch, or one of another type than the input port of the gadget.
    NoPatch { qubit: Qubit, gadget: String },
    /// An operation should begin while another one still takes the qubit.
    Busy { qubit: Qubit, until: Cycle },
    /// The qubit belongs to another partition.
    Elsewhere(Qubit),
    /// Too many operations are on their way. There is room again once the outcomes of some of them are delivered.
    Full,
    /// The machine, or the partition that should hand over a qubit, has stopped for this reason. Of several errors, it is the first one,
    /// which the partition where it happened has returned.
    Stopped(String),
    /// Somebody has taken these outcomes before.
    Taken,
    /// The system refuses a thread, or its CPU.
    Thread(std::io::Error),
}

impl fmt::Display for LiveError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(message) => formatter.write_str(message),
            Self::Sampler(error) => error.fmt(formatter),
            Self::NoPatch { qubit, gadget } => write!(formatter, "qubit {} has no patch for {gadget}", qubit.0),
            Self::Busy { qubit, until } => write!(formatter, "qubit {} is busy until cycle {until}", qubit.0),
            Self::Elsewhere(qubit) => write!(formatter, "qubit {} belongs to another partition", qubit.0),
            Self::Taken => formatter.write_str("somebody has taken these outcomes before"),
            Self::Full => formatter.write_str("too many operations are on their way"),
            Self::Thread(error) => write!(formatter, "a thread of the machine cannot start: {error}"),
            Self::Stopped(reason) => write!(formatter, "the machine has stopped: {reason}"),
        }
    }
}

impl std::error::Error for LiveError {}

impl From<JitSampleError> for LiveError {
    fn from(error: JitSampleError) -> Self {
        Self::Sampler(error)
    }
}

pub type Result<T> = std::result::Result<T, LiveError>;

fn invalid<T>(message: impl Into<String>) -> Result<T> {
    Err(LiveError::Invalid(message.into()))
}
