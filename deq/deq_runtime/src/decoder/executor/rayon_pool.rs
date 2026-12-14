//! A single Rayon pool shared by every graph.
//!
//! Solvers for loaded graphs are pooled per graph and checked out by whichever
//! pool thread runs a request; requests for unregistered graphs build a fresh
//! solver each time. Work submitted from a pool thread runs inline.

use super::{CacheKey, InFlight, SolveJob};
use crate::decoder::backend::{DecodeError, Solver, decode_error_status};
use crate::decoder::worker_trace::WorkerTrace;
use hashbrown::{HashMap, HashSet};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use tokio::sync::{Semaphore, oneshot};
use tonic::Status;

pub struct RayonExecutor {
    pool: Arc<rayon::ThreadPool>,
    /// Bounds admitted work to the pool's threads, so queued requests stay cancellable.
    pub(crate) work_slots: Arc<Semaphore>,
    /// The thread driving a caller-participating pool, woken when it receives work.
    caller: Option<std::thread::Thread>,
    /// Idle solvers of loaded graphs.
    pub(crate) solvers: Mutex<HashMap<CacheKey, Vec<Box<dyn Solver>>>>,
}

impl RayonExecutor {
    /// A pool of `threads` threads, or one per logical core for 0.
    ///
    /// # Panics
    /// Panics when the pool cannot be created.
    #[must_use]
    pub fn new(threads: usize) -> Self {
        let mut builder = rayon::ThreadPoolBuilder::new();
        if threads != 0 {
            builder = builder.num_threads(threads);
        }
        let pool = builder
            .panic_handler(|error| eprintln!("rayon pool thread panicked: {error:?}"))
            .build()
            .expect("creating thread pool failed");
        Self::with_pool(Arc::new(pool))
    }

    /// Run on an existing pool. Construct on the thread driving a
    /// caller-participating pool so queued jobs can wake it.
    #[must_use]
    pub fn with_pool(pool: Arc<rayon::ThreadPool>) -> Self {
        Self {
            caller: pool.current_thread_index().map(|_| std::thread::current()),
            work_slots: Arc::new(Semaphore::new(pool.current_num_threads())),
            pool,
            solvers: Mutex::default(),
        }
    }

    #[must_use]
    pub fn pool(&self) -> &Arc<rayon::ThreadPool> {
        &self.pool
    }

    #[must_use]
    pub fn capacity(&self) -> usize {
        self.pool.current_num_threads()
    }

    pub(crate) fn schedule(&self, work: impl FnOnce() + Send + 'static) {
        if self.pool.current_thread_index().is_some() && crate::misc::pool_executor::inline_cpu_allowed() {
            crate::misc::pool_executor::flush_local(&self.pool);
            work();
        } else {
            self.pool.spawn(move || crate::misc::pool_executor::execute_cpu(work));
            if let Some(caller) = &self.caller {
                caller.unpark();
            }
        }
    }

    pub(super) fn evict(&self, decoder: u64, graphs: Option<&HashSet<u64>>) {
        if let Some(graphs) = graphs {
            let removed: Vec<_> = {
                let mut solvers = self.solvers.lock().unwrap();
                graphs
                    .iter()
                    .filter_map(|&graph| solvers.remove(&CacheKey { decoder, graph }))
                    .collect()
            };
            drop(removed);
        } else {
            let removed: Vec<_> = {
                let mut solvers = self.solvers.lock().unwrap();
                let keys: Vec<_> = solvers
                    .keys()
                    .copied()
                    .filter(|key| key.decoder == decoder)
                    .collect();
                keys.into_iter()
                    .filter_map(|key| solvers.remove(&key))
                    .collect()
            };
            drop(removed);
        }
    }

    pub(super) async fn run<R: Send + 'static>(
        &self,
        job: SolveJob,
        operation: impl FnOnce(&mut dyn Solver, &mut WorkerTrace) -> Result<R, DecodeError> + Send + 'static,
    ) -> Result<R, Status> {
        let SolveJob {
            decoder,
            graph,
            backend,
            name,
            reset,
            in_flight,
        } = job;
        let slot = Arc::clone(&self.work_slots)
            .acquire_owned()
            .await
            .map_err(|_| Status::unavailable("decoder execution closed"))?;
        let key = CacheKey {
            decoder,
            graph: graph.source.identity(),
        };
        let pooled = graph.loaded;
        let cached = if pooled {
            self.solvers.lock().unwrap().get_mut(&key).and_then(Vec::pop)
        } else {
            None
        };
        let mut trace = WorkerTrace::new(name);
        trace.property("created_instance", || cached.is_none().to_string());
        let (response, received) = oneshot::channel();
        let source = Arc::clone(&graph.source);
        self.schedule(move || {
            let in_flight: InFlight = in_flight;
            trace.event("worker_started");
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut solver = match cached {
                    Some(solver) => solver,
                    None => source.prepared(backend.as_ref())?.instantiate(),
                };
                trace.event("initialized");
                let result = operation(solver.as_mut(), &mut trace)?;
                // A solver that cannot reset is discarded; its correction stands.
                let reusable =
                    !pooled || !reset || std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| solver.reset())).is_ok();
                if !reusable {
                    eprintln!("decoder reset panicked on a Rayon worker; discarding its instance");
                }
                Ok((result, (pooled && reusable).then_some(solver)))
            }));
            trace.event("worker_finished");
            trace.finish();
            drop(source);
            let result = result.unwrap_or_else(|_| {
                eprintln!("decoder panicked on a Rayon worker");
                Err(DecodeError::Backend("decoder worker panicked".into()))
            });
            // A cancelled caller releases the slot and the in-flight count only
            // once the worker is done; otherwise the caller does, after caching
            // the solver, so that a reset waiting for no work in flight sees it.
            let _ = response.send((result, slot, in_flight));
        });
        let (result, slot, in_flight) = received
            .await
            .map_err(|_| Status::internal("decoder worker stopped before returning a result"))?;
        let (result, solver) = result.map_err(|error| decode_error_status(&error))?;
        if let Some(solver) = solver {
            let mut solvers = self.solvers.lock().unwrap();
            if !graph.retired.load(Ordering::Acquire) {
                solvers.entry(key).or_default().push(solver);
            }
        }
        drop(slot);
        drop(in_flight);
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::backend::DecodeRequest;
    use crate::decoder::blackbox_decoder::ParityFactor;
    use std::sync::{Weak, mpsc};

    struct DropProbe {
        executor: Weak<RayonExecutor>,
        dropped: mpsc::Sender<bool>,
    }

    impl Solver for DropProbe {
        fn decode(&mut self, _request: DecodeRequest<'_>) -> Result<ParityFactor, DecodeError> {
            unreachable!("eviction must not decode")
        }

        fn reset(&mut self) {}
    }

    impl Drop for DropProbe {
        fn drop(&mut self) {
            let executor = self.executor.upgrade().unwrap();
            self.dropped.send(executor.solvers.try_lock().is_ok()).unwrap();
        }
    }

    #[test]
    fn targeted_eviction_drops_only_requested_solvers_outside_the_cache_lock() {
        let executor = Arc::new(RayonExecutor::new(1));
        let (sender, received) = mpsc::channel();
        let target = CacheKey { decoder: 1, graph: 10 };
        let retained = CacheKey { decoder: 1, graph: 20 };
        let other_decoder = CacheKey { decoder: 2, graph: 10 };
        {
            let mut solvers = executor.solvers.lock().unwrap();
            solvers.insert(
                target,
                vec![Box::new(DropProbe {
                    executor: Arc::downgrade(&executor),
                    dropped: sender.clone(),
                })],
            );
            solvers.insert(retained, vec![]);
            solvers.insert(
                other_decoder,
                vec![Box::new(DropProbe {
                    executor: Arc::downgrade(&executor),
                    dropped: sender.clone(),
                })],
            );
        }
        executor.evict(1, Some(&HashSet::from_iter([10, 99])));
        assert!(received.try_recv().unwrap(), "solver destruction held the cache mutex");
        {
            let solvers = executor.solvers.lock().unwrap();
            assert!(!solvers.contains_key(&target));
            assert!(solvers.contains_key(&retained));
            assert!(solvers.contains_key(&other_decoder));
        }
        executor.evict(1, None);
        assert!(received.try_recv().is_err(), "bulk eviction removed another decoder");
        executor.evict(2, None);
        assert!(received.try_recv().unwrap(), "bulk solver destruction held the cache mutex");
        let solvers = executor.solvers.lock().unwrap();
        assert!(!solvers.contains_key(&retained));
        assert!(!solvers.contains_key(&other_decoder));
    }
}
