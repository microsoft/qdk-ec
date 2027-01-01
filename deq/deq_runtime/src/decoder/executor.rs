//! Executors decide where solvers live and run.
//!
//! A [`super::Decoder`] validates requests and owns its registered graphs; an
//! executor owns solver state and runs solves for any backend. Executors are
//! shared, so a hard decoder and its gap decoder can use the same workers.

mod pinned_pools;
mod rayon_pool;

use super::SharedDecodingHypergraph;
use super::backend::{DecodeError, DecoderBackend, ExecutorConfig, Solver};
use super::worker_trace::WorkerTrace;
use hashbrown::HashSet;
pub use pinned_pools::{DecoderPoolConfig, PinnedPools};
#[cfg(all(test, target_os = "linux"))]
pub(crate) use pinned_pools::{numa_node, tests};
pub use rayon_pool::RayonExecutor;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use tokio::sync::watch;
use tonic::Status;

/// Where a decoder's solvers run.
///
/// Further executors can serve the same jobs elsewhere, for example solver
/// hosts reached over RDMA for distributed decoding across a datacenter:
/// a job needs only the graph, backend, and request, and returns a correction.
pub enum DecoderExecutor {
    /// One Rayon pool; solvers move between its threads.
    Rayon(RayonExecutor),
    /// CPU-pinned workers grouped into NUMA-local pools; each worker keeps the
    /// solvers it builds and serves requests for their graphs.
    PinnedPools(PinnedPools),
}

impl DecoderExecutor {
    /// The executor selected by a decoder configuration's `parallel` or `pools`.
    ///
    /// # Errors
    /// Fails when both are set or the pools cannot be started.
    pub fn from_config(config: &ExecutorConfig) -> Result<Self, String> {
        match (config.parallel, config.pools.is_empty()) {
            (_, true) => Ok(Self::Rayon(RayonExecutor::new(config.parallel))),
            (0, false) => PinnedPools::new(&config.pools)
                .map(Self::PinnedPools)
                .map_err(|error| format!("cannot create decoder pools: {error}")),
            _ => Err("configure either parallel or pools, not both".into()),
        }
    }

    /// Solvers that can run at once.
    #[must_use]
    pub fn capacity(&self) -> usize {
        match self {
            Self::Rayon(executor) => executor.capacity(),
            Self::PinnedPools(pools) => pools.capacity(),
        }
    }

    /// The Rayon pool, which callers may share for their own CPU work.
    #[must_use]
    pub fn rayon_pool(&self) -> Option<&Arc<rayon::ThreadPool>> {
        match self {
            Self::Rayon(executor) => Some(executor.pool()),
            Self::PinnedPools(_) => None,
        }
    }

    pub(super) async fn run<R: Send + 'static>(
        &self,
        job: SolveJob,
        operation: impl FnOnce(&mut dyn Solver, &mut WorkerTrace) -> Result<R, DecodeError> + Send + 'static,
    ) -> Result<R, Status> {
        match self {
            Self::Rayon(executor) => executor.run(job, operation).await,
            Self::PinnedPools(pools) => pools.run(job, operation).await,
        }
    }

    /// Build a solver for the job's graph on every worker of the pools configured with `prebuild`.
    pub(super) async fn prebuild(&self, job: impl Fn() -> SolveJob) -> Result<(), Status> {
        match self {
            Self::Rayon(_) => Ok(()),
            Self::PinnedPools(pools) => pools.prebuild(job).await,
        }
    }

    /// Drop a decoder's solvers for `graphs`, or for every graph.
    pub(super) async fn evict(&self, decoder: u64, graphs: Option<Arc<HashSet<u64>>>) -> Result<(), Status> {
        match self {
            Self::Rayon(executor) => {
                executor.evict(decoder, graphs.as_deref());
                Ok(())
            }
            Self::PinnedPools(pools) => pools.evict(decoder, graphs).await,
        }
    }

    /// Start dropping a decoder's idle solvers for `graphs`, or for every graph, without waiting.
    pub(super) fn release(&self, decoder: u64, graphs: Option<&HashSet<u64>>) {
        match self {
            Self::Rayon(executor) => executor.evict(decoder, graphs),
            Self::PinnedPools(pools) => {
                let graphs = graphs.map(|graphs| Arc::new(graphs.clone()));
                if let Err(error) = pools.enqueue_eviction(decoder, graphs.as_ref()) {
                    eprintln!("decoder cache cleanup failed: {error}");
                }
            }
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
    /// Counts the solvers built.
    pub built: Arc<AtomicU64>,
}

impl SolveJob {
    pub fn key(&self) -> CacheKey {
        CacheKey {
            decoder: self.decoder,
            graph: self.graph.source.identity(),
        }
    }
}
