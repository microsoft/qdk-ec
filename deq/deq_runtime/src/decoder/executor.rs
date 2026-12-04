//! Executors decide where solvers live and run.
//!
//! A [`super::Decoder`] validates requests and owns its registered graphs; an
//! executor owns solver state and runs solves for any backend. Executors are
//! shared, so a hard decoder and its gap decoder can use the same workers.

mod rayon_pool;

use super::SharedDecodingHypergraph;
use super::backend::{DecodeError, DecoderBackend, ExecutorConfig, Solver};
use super::worker_trace::WorkerTrace;
use hashbrown::HashSet;
pub use rayon_pool::RayonExecutor;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use tokio::sync::watch;
use tonic::Status;

/// Where a decoder's solvers run.
pub enum DecoderExecutor {
    /// One Rayon pool; solvers move between its threads.
    Rayon(RayonExecutor),
}

impl DecoderExecutor {
    /// The Rayon executor selected by a decoder configuration's `parallel`.
    ///
    /// # Panics
    /// Panics when the pool cannot be created.
    pub fn from_config(config: &ExecutorConfig) -> Result<Self, String> {
        Ok(Self::Rayon(RayonExecutor::new(config.parallel)))
    }

    /// Solvers that can run at once.
    #[must_use]
    pub fn capacity(&self) -> usize {
        match self {
            Self::Rayon(executor) => executor.capacity(),
        }
    }

    /// The Rayon pool, which callers may share for their own CPU work.
    #[must_use]
    pub fn rayon_pool(&self) -> Option<&Arc<rayon::ThreadPool>> {
        match self {
            Self::Rayon(executor) => Some(executor.pool()),
        }
    }

    pub(super) async fn run<R: Send + 'static>(
        &self,
        job: SolveJob,
        operation: impl FnOnce(&mut dyn Solver, &mut WorkerTrace) -> Result<R, DecodeError> + Send + 'static,
    ) -> Result<R, Status> {
        match self {
            Self::Rayon(executor) => executor.run(job, operation).await,
        }
    }

    /// Drop a decoder's solvers for `graphs`, or for every graph.
    pub(super) async fn evict(&self, decoder: u64, graphs: Option<Arc<HashSet<u64>>>) -> Result<(), Status> {
        match self {
            Self::Rayon(executor) => {
                executor.evict(decoder, graphs.as_deref());
                Ok(())
            }
        }
    }

    /// Drop a decoder's idle solvers without waiting for admitted work.
    pub(super) fn release(&self, decoder: u64, graphs: Option<&HashSet<u64>>) {
        match self {
            Self::Rayon(executor) => executor.evict(decoder, graphs),
        }
    }
}

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

/// A process-unique identity for decoders, graphs, and solvers.
pub(crate) fn next_identity() -> u64 {
    NEXT_ID
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |value| value.checked_add(1))
        .expect("decoder cache identities exhausted")
}

/// Solver state belongs to one decoder and one graph.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) struct CacheKey {
    pub decoder: u64,
    pub graph: u64,
}

/// A graph as a decoder sees it: loaded under a handle, or shared by its caller.
#[derive(Clone)]
pub(crate) struct GraphRef {
    pub source: Arc<SharedDecodingHypergraph>,
    /// Set when the handle is unloaded or the decoder resets or drops.
    pub retired: Arc<AtomicBool>,
    pub loaded: bool,
}

/// Counts a request until its executor finishes with it, even if the caller gives up.
pub(crate) struct InFlight(pub watch::Sender<usize>);

impl InFlight {
    pub fn new(counter: &watch::Sender<usize>) -> Self {
        counter.send_modify(|count| *count += 1);
        Self(counter.clone())
    }
}

impl Drop for InFlight {
    fn drop(&mut self) {
        self.0.send_modify(|count| *count -= 1);
    }
}

/// One solve or solver construction for a decoder's graph.
pub(crate) struct SolveJob {
    pub decoder: u64,
    pub graph: GraphRef,
    pub backend: Arc<dyn DecoderBackend>,
    /// Trace record name.
    pub name: &'static str,
    /// Reset the solver after a successful operation so it can be reused.
    pub reset: bool,
    pub in_flight: InFlight,
}
