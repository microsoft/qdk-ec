//! CPU-pinned worker pools, one per NUMA-local CPU list.
//!
//! Each worker is an OS thread bound to one CPU that owns the solvers it has
//! built; only requests and results cross worker boundaries. Requests go to an
//! idle worker that already holds a solver for their graph, cold construction
//! is bounded per pool, and each pool prepares a graph once in its own memory.

use super::{CacheKey, GraphRef, InFlight, SolveJob, next_identity};
use crate::decoder::SharedDecodingHypergraph;
use crate::decoder::backend::{DecodeError, PreparedSolver, Solver, decode_error_status};
use crate::decoder::worker_trace::WorkerTrace;
use hashbrown::{HashMap, HashSet};
use serde::{Deserialize, Serialize};
use std::io;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock, Weak, mpsc};
#[cfg(feature = "cli")]
use structdoc::StructDoc;
use tokio::sync::{Notify, Semaphore, oneshot};
use tonic::Status;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "cli", derive(StructDoc))]
#[serde(deny_unknown_fields)]
pub struct DecoderPoolConfig {
    /// Optional unique pool name.
    #[serde(default)]
    pub name: String,
    /// Comma-separated CPU numbers or inclusive ranges, all on one NUMA node.
    pub cpus: String,
    /// Maximum concurrent cold initializations in this pool.
    #[serde(default = "default_initializations")]
    pub max_initializations: usize,
    /// Microseconds an idle worker polls for work before sleeping (0 sleeps at
    /// once). Polling avoids OS wakeup and CPU idle-state exit latency.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub idle_spin_us: u64,
    /// Whether every worker builds its solver for a graph when the graph is
    /// loaded, instead of all but one when a request first needs them. Loading
    /// takes longer; no later request waits for construction.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub prebuild: bool,
}

#[allow(clippy::trivially_copy_pass_by_ref, reason = "serde skip predicates take references")]
fn is_zero(value: &u64) -> bool {
    *value == 0
}

fn default_initializations() -> usize {
    1
}

/// A solver kept by the worker that built it, with the setup it was built from.
pub(super) struct CachedSolver {
    pub solver: Box<dyn Solver>,
    /// Keeps the pool's shared setup alive while any of its solvers is cached.
    pub _prepared: Arc<dyn PreparedSolver>,
    pub id: u64,
}

pub(super) struct CachedValue {
    pub owner: Weak<SharedDecodingHypergraph>,
    pub value: Box<CachedSolver>,
}

pub(super) type WorkerCache = HashMap<CacheKey, CachedValue>;
type Work = Box<dyn FnOnce(&mut WorkerCache) + Send>;

enum Message {
    Run {
        key: CacheKey,
        work: Work,
    },
    Evict {
        decoder: u64,
        graphs: Option<Arc<HashSet<u64>>>,
        done: oneshot::Sender<()>,
    },
}

struct Domain {
    id: usize,
    name: String,
    workers: Vec<usize>,
    busy: AtomicUsize,
    initializing: AtomicUsize,
    max_initializations: usize,
    idle_spin: std::time::Duration,
    prebuild: bool,
    prepared: Mutex<HashMap<CacheKey, Weak<dyn PreparedSolver>>>,
}

#[repr(align(128))]
struct WorkerState {
    id: usize,
    cpu: usize,
    domain: Arc<Domain>,
    busy: AtomicBool,
    cached: RwLock<HashSet<CacheKey>>,
    notify: Arc<Notify>,
}

struct Worker {
    state: Arc<WorkerState>,
    sender: mpsc::Sender<Message>,
    control: Mutex<WorkerControl>,
}

#[derive(Default)]
struct WorkerControl {
    active: Option<CacheKey>,
    evictions: Vec<Message>,
}

pub struct PinnedPools {
    domains: Vec<Arc<Domain>>,
    workers: Vec<Arc<Worker>>,
    notify: Arc<Notify>,
    pub(crate) admission: Arc<Semaphore>,
}

pub(super) struct WorkerLease {
    worker: Arc<Worker>,
    key: CacheKey,
    initializing: bool,
}

impl Drop for WorkerLease {
    fn drop(&mut self) {
        self.initialized();
        let mut control = self.worker.control.lock().unwrap();
        for eviction in control.evictions.drain(..) {
            if let Message::Evict { decoder, graphs, .. } = &eviction {
                remove_cached(&self.worker.state, *decoder, graphs.as_deref());
            }
            if self.worker.sender.send(eviction).is_err() {
                eprintln!("decoder worker stopped before cache eviction");
            }
        }
        control.active = None;
        self.worker.state.domain.busy.fetch_sub(1, Ordering::Relaxed);
        self.worker.state.busy.store(false, Ordering::Release);
        self.worker.state.notify.notify_waiters();
    }
}

impl WorkerLease {
    pub(super) fn initialized(&mut self) {
        if self.initializing {
            self.initializing = false;
            self.worker.state.domain.initializing.fetch_sub(1, Ordering::Release);
            self.worker.state.notify.notify_waiters();
        }
    }

    pub(super) fn identity(&self) -> (usize, usize, usize) {
        (self.worker.state.domain.id, self.worker.state.id, self.worker.state.cpu)
    }

    pub(super) fn cache_inserted(&self, key: CacheKey) {
        self.worker.state.cached.write().unwrap().insert(key);
    }

    pub(super) fn cache_removed(&self, key: CacheKey) {
        self.worker.state.cached.write().unwrap().remove(&key);
    }

    /// This pool's setup for `key`, built at most once while any solver uses it.
    pub(super) fn prepared(
        &self,
        key: CacheKey,
        build: impl FnOnce() -> Result<Arc<dyn PreparedSolver>, DecodeError>,
    ) -> Result<Arc<dyn PreparedSolver>, DecodeError> {
        let mut prepared = self.worker.state.domain.prepared.lock().unwrap();
        if let Some(value) = prepared.get(&key).and_then(Weak::upgrade) {
            return Ok(value);
        }
        prepared.retain(|_, value| value.strong_count() > 0);
        let value = std::panic::catch_unwind(std::panic::AssertUnwindSafe(build))
            .map_err(|_| DecodeError::Backend("decoder panicked while preparing graph".into()))??;
        prepared.insert(key, Arc::downgrade(&value));
        Ok(value)
    }

    pub(super) fn submit(self, run: impl FnOnce(&mut WorkerCache, Self) + Send + 'static) -> Result<(), Status> {
        let sender = self.worker.sender.clone();
        sender
            .send(Message::Run {
                key: self.key,
                work: Box::new(move |cache| run(cache, self)),
            })
            .map_err(|_| Status::unavailable("decoder worker stopped"))
    }
}

impl PinnedPools {
    /// Start one pinned worker per listed CPU.
    ///
    /// # Errors
    /// Fails for invalid or overlapping CPU lists, pools spanning NUMA nodes,
    /// or workers that cannot be started or pinned.
    pub fn new(configurations: &[DecoderPoolConfig]) -> io::Result<Self> {
        let parsed = validate_pools(configurations)?;
        let capacity = parsed.iter().map(|(_, cpus)| cpus.len()).sum();
        let notify = Arc::new(Notify::new());
        let mut domains = Vec::new();
        let mut workers = Vec::with_capacity(capacity);
        for (domain_id, (configuration, cpus)) in parsed.into_iter().enumerate() {
            let domain = Arc::new(Domain {
                id: domain_id,
                name: if configuration.name.is_empty() {
                    format!("pool-{domain_id}")
                } else {
                    configuration.name.clone()
                },
                workers: (workers.len()..workers.len() + cpus.len()).collect(),
                busy: AtomicUsize::new(0),
                initializing: AtomicUsize::new(0),
                max_initializations: configuration.max_initializations,
                idle_spin: std::time::Duration::from_micros(configuration.idle_spin_us),
                prebuild: configuration.prebuild,
                prepared: Mutex::new(HashMap::new()),
            });
            for (index, cpu) in cpus.into_iter().enumerate() {
                let state = Arc::new(WorkerState {
                    id: index,
                    cpu,
                    domain: Arc::clone(&domain),
                    busy: AtomicBool::new(false),
                    cached: RwLock::new(HashSet::new()),
                    notify: Arc::clone(&notify),
                });
                let (sender, receiver) = mpsc::channel();
                let (started, ready) = mpsc::sync_channel(0);
                let owner = Arc::clone(&state);
                std::thread::Builder::new()
                    .name(format!("deq-p{domain_id}-w{index}"))
                    .spawn(move || {
                        let affinity = bind_cpu(cpu);
                        let success = affinity.is_ok();
                        if started.send(affinity).is_err() || !success {
                            return;
                        }
                        worker_loop(&owner, &receiver);
                    })?;
                ready
                    .recv()
                    .map_err(|_| io::Error::other("decoder worker exited during startup"))??;
                workers.push(Arc::new(Worker {
                    state,
                    sender,
                    control: Mutex::new(WorkerControl::default()),
                }));
            }
            domains.push(domain);
        }
        Ok(Self {
            domains,
            workers,
            notify,
            admission: Arc::new(Semaphore::new(capacity)),
        })
    }

    #[must_use]
    pub fn capacity(&self) -> usize {
        self.workers.len()
    }

    pub(super) async fn reserve(&self, key: CacheKey) -> WorkerLease {
        loop {
            let notified = self.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if let Some(lease) = self.try_reserve(key) {
                return lease;
            }
            notified.await;
        }
    }

    /// An idle worker of the pool that has no solver for the key, or `None` once all have one or are building it.
    async fn reserve_cold(&self, domain: &Domain, key: CacheKey) -> Option<WorkerLease> {
        loop {
            let notified = self.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            let mut is_missing = false;
            for &index in &domain.workers {
                let worker = &self.workers[index];
                let mut control = worker.control.lock().unwrap();
                if control.active == Some(key) || worker.state.cached.read().unwrap().contains(&key) {
                    continue;
                }
                is_missing = true;
                if let Some(lease) = Self::lease(worker, &mut control, key, true) {
                    return Some(lease);
                }
            }
            if !is_missing {
                return None;
            }
            notified.await;
        }
    }

    /// Take a worker if it is idle and, for a new solver, if its pool may initialize another one. Workers become busy or idle
    /// only while their control is locked.
    fn lease(worker: &Arc<Worker>, control: &mut WorkerControl, key: CacheKey, initializing: bool) -> Option<WorkerLease> {
        let domain = &worker.state.domain;
        if worker.state.busy.load(Ordering::Acquire) {
            return None;
        }
        if initializing {
            domain
                .initializing
                .try_update(Ordering::Acquire, Ordering::Relaxed, |count| {
                    (count < domain.max_initializations).then_some(count + 1)
                })
                .ok()?;
        }
        worker.state.busy.store(true, Ordering::Release);
        domain.busy.fetch_add(1, Ordering::Relaxed);
        control.active = Some(key);
        Some(WorkerLease {
            worker: Arc::clone(worker),
            key,
            initializing,
        })
    }

    fn try_reserve(&self, key: CacheKey) -> Option<WorkerLease> {
        let mut domains: Vec<_> = self.domains.iter().collect();
        domains.sort_by_key(|domain| {
            scaled_load(domain.busy.load(Ordering::Relaxed), domain.workers.len(), self.workers.len())
        });
        for cached in [true, false] {
            for domain in &domains {
                for &index in &domain.workers {
                    let worker = &self.workers[index];
                    if worker.state.busy.load(Ordering::Relaxed) {
                        continue;
                    }
                    let mut control = worker.control.lock().unwrap();
                    if worker.state.cached.read().unwrap().contains(&key) != cached {
                        continue;
                    }
                    if let Some(lease) = Self::lease(worker, &mut control, key, !cached) {
                        return Some(lease);
                    }
                }
            }
        }
        None
    }

    pub(super) fn enqueue_eviction(
        &self,
        decoder: u64,
        graphs: Option<&Arc<HashSet<u64>>>,
    ) -> Result<Vec<oneshot::Receiver<()>>, Status> {
        let mut completions = Vec::with_capacity(self.workers.len());
        for worker in &self.workers {
            let mut control = worker.control.lock().unwrap();
            let selected =
                |key: &CacheKey| key.decoder == decoder && graphs.as_ref().is_none_or(|ids| ids.contains(&key.graph));
            if !control.active.as_ref().is_some_and(selected) && !worker.state.cached.read().unwrap().iter().any(selected) {
                continue;
            }
            remove_cached(&worker.state, decoder, graphs.map(Arc::as_ref));
            let (done, completion) = oneshot::channel();
            let message = Message::Evict {
                decoder,
                graphs: graphs.cloned(),
                done,
            };
            if control.active.is_some() {
                control.evictions.push(message);
            } else {
                worker
                    .sender
                    .send(message)
                    .map_err(|_| Status::unavailable("decoder worker stopped during eviction"))?;
            }
            completions.push(completion);
        }
        Ok(completions)
    }

    pub(super) async fn evict(&self, decoder: u64, graphs: Option<Arc<HashSet<u64>>>) -> Result<(), Status> {
        for completion in self.enqueue_eviction(decoder, graphs.as_ref())? {
            completion
                .await
                .map_err(|_| Status::unavailable("decoder worker stopped during eviction"))?;
        }
        Ok(())
    }

    /// Build a solver for the job's graph on every worker of the pools with
    /// `prebuild` that has none. Like a request, it takes one idle worker at a
    /// time for each of the pool's `max_initializations`, so that other requests
    /// are served meanwhile, also those for this graph.
    pub(super) async fn prebuild(&self, job: impl Fn() -> SolveJob) -> Result<(), Status> {
        let job = &job;
        let builders = self.domains.iter().filter(|domain| domain.prebuild).flat_map(|domain| {
            (0..domain.max_initializations).map(move |_| async move {
                loop {
                    let job = job();
                    if job.graph.retired.load(Ordering::Acquire) {
                        return Ok(());
                    }
                    let Some(lease) = self.reserve_cold(domain, job.key()).await else {
                        return Ok(());
                    };
                    let trace = WorkerTrace::new(job.name);
                    Self::run_on(lease, job, trace, (), |_, _| Ok(())).await?;
                }
            })
        });
        futures_util::future::try_join_all(builders).await.map(|_| ())
    }

    /// Run `operation` on a worker's solver for the job's graph, building and
    /// caching one there if the worker has none. A solver stays cached while
    /// its graph is registered or otherwise shared and its last request succeeded.
    pub(super) async fn run<R: Send + 'static>(
        &self,
        job: SolveJob,
        operation: impl FnOnce(&mut dyn Solver, &mut WorkerTrace) -> Result<R, DecodeError> + Send + 'static,
    ) -> Result<R, Status> {
        let mut trace = WorkerTrace::new(job.name);
        let permit = Arc::clone(&self.admission)
            .acquire_owned()
            .await
            .map_err(|_| Status::unavailable("decoder executor closed"))?;
        trace.event("admitted");
        let lease = self.reserve(job.key()).await;
        Self::run_on(lease, job, trace, permit, operation).await
    }

    /// Run a job on a reserved worker, which is free again before the answer. `held` is dropped then, too.
    async fn run_on<R: Send + 'static>(
        lease: WorkerLease,
        job: SolveJob,
        mut trace: WorkerTrace,
        held: impl Send + 'static,
        operation: impl FnOnce(&mut dyn Solver, &mut WorkerTrace) -> Result<R, DecodeError> + Send + 'static,
    ) -> Result<R, Status> {
        let key = job.key();
        let SolveJob {
            graph,
            backend,
            reset,
            in_flight,
            built,
            ..
        } = job;
        let (pool, worker, cpu) = lease.identity();
        trace.property("pool", || pool.to_string());
        trace.property("worker", || worker.to_string());
        trace.property("cpu", || cpu.to_string());
        trace.property("graph", || key.graph.to_string());
        let (response, received) = oneshot::channel();
        lease.submit(move |cache, mut lease| {
            let in_flight: InFlight = in_flight;
            trace.event("worker_started");
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let cached = cache.remove(&key);
                let created = cached.is_none();
                trace.property("created_instance", || created.to_string());
                let mut instance = if let Some(cached) = cached {
                    cached.value
                } else {
                    trace.resources("construction_start");
                    let prepared = lease.prepared(key, || {
                        let local = Arc::new(graph.source.graph().clone());
                        backend.prepare(local).map_err(DecodeError::InvalidInput)
                    })?;
                    trace.event("graph_prepared");
                    trace.resources("graph_prepared");
                    let solver = prepared.instantiate();
                    built.fetch_add(1, Ordering::Relaxed);
                    trace.resources("construction_end");
                    Box::new(CachedSolver {
                        solver,
                        _prepared: prepared,
                        id: next_identity(),
                    })
                };
                trace.property("instance", || instance.id.to_string());
                trace.event("initialized");
                lease.initialized();
                let result = operation(instance.solver.as_mut(), &mut trace);
                // A solver that cannot reset is discarded; its correction stands.
                let reusable = result.is_ok() && (!reset || reset_solver(instance.solver.as_mut(), pool, worker));
                if reusable && retained(&graph) {
                    cache.insert(
                        key,
                        CachedValue {
                            owner: Arc::downgrade(&graph.source),
                            value: instance,
                        },
                    );
                    if created {
                        lease.cache_inserted(key);
                    }
                } else {
                    lease.cache_removed(key);
                }
                result
            }));
            let result = if let Ok(result) = result {
                result
            } else {
                eprintln!("decoder panicked in pool {pool}, worker {worker}");
                Err(DecodeError::Backend("decoder worker panicked".into()))
            };
            if result.is_err() {
                lease.cache_removed(key);
            }
            trace.event("worker_finished");
            drop(trace);
            // Free the worker before answering, so that the caller's next
            // request finds it idle with its solver cached.
            drop(lease);
            drop(held);
            drop(in_flight);
            let _ = response.send(result);
        })?;
        received
            .await
            .map_err(|_| Status::internal("decoder worker stopped before returning a result"))?
            .map_err(|error| decode_error_status(&error))
    }
}

/// Reset `solver` for reuse; a panicking reset discards it.
fn reset_solver(solver: &mut dyn Solver, pool: usize, worker: usize) -> bool {
    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| solver.reset())).is_ok() {
        return true;
    }
    eprintln!("decoder reset panicked in pool {pool}, worker {worker}; discarding its instance");
    false
}

/// The busy fraction of a pool of `size` workers, scaled by all `total` workers.
fn scaled_load(busy: usize, size: usize, total: usize) -> usize {
    busy * total / size
}

/// Whether a solver may outlive its request: its graph is still registered
/// or held by someone other than this request.
fn retained(graph: &GraphRef) -> bool {
    !graph.retired.load(Ordering::Acquire) && Arc::strong_count(&graph.source) > 1
}

fn remove_cached(state: &WorkerState, decoder: u64, graphs: Option<&HashSet<u64>>) {
    state
        .cached
        .write()
        .unwrap()
        .retain(|key| key.decoder != decoder || graphs.is_some_and(|ids| !ids.contains(&key.graph)));
}

fn next_message(receiver: &mpsc::Receiver<Message>, idle_spin: std::time::Duration) -> Option<Message> {
    crate::misc::sync::spin_for(idle_spin, || match receiver.try_recv() {
        Ok(message) => Some(Some(message)),
        Err(mpsc::TryRecvError::Disconnected) => Some(None),
        Err(mpsc::TryRecvError::Empty) => None,
    })
    .unwrap_or_else(|| receiver.recv().ok())
}

fn worker_loop(state: &WorkerState, receiver: &mpsc::Receiver<Message>) {
    let mut cache = WorkerCache::new();
    while let Some(message) = next_message(receiver, state.domain.idle_spin) {
        match message {
            Message::Run { key, work } => {
                if !cache.contains_key(&key) {
                    cache.retain(|key, entry| {
                        if entry.owner.strong_count() == 0 {
                            state.cached.write().unwrap().remove(key);
                            false
                        } else {
                            true
                        }
                    });
                }
                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work(&mut cache))).is_err() {
                    eprintln!("decoder task panicked in pool {}", state.domain.name);
                }
            }
            Message::Evict { decoder, graphs, done } => {
                let keep =
                    |key: &CacheKey| key.decoder != decoder || graphs.as_ref().is_some_and(|ids| !ids.contains(&key.graph));
                cache.retain(|key, _| keep(key));
                state.cached.write().unwrap().retain(keep);
                state.domain.prepared.lock().unwrap().retain(|key, _| keep(key));
                // A cancelled caller does not cancel worker-local cleanup.
                let _ = done.send(());
            }
        }
    }
}

pub(super) fn parse_cpus(value: &str) -> io::Result<Vec<usize>> {
    let mut cpus = Vec::new();
    let mut seen = HashSet::new();
    for item in value.split(',') {
        let item = item.trim();
        let (start, end) = item.split_once('-').unwrap_or((item, item));
        let start = start.parse::<usize>().map_err(|_| invalid_cpu_list(value))?;
        let end = end.parse::<usize>().map_err(|_| invalid_cpu_list(value))?;
        if start > end || end >= 1024 {
            return Err(invalid_cpu_list(value));
        }
        for cpu in start..=end {
            if !seen.insert(cpu) {
                return Err(invalid_cpu_list(value));
            }
            cpus.push(cpu);
        }
    }
    if cpus.is_empty() {
        return Err(invalid_cpu_list(value));
    }
    Ok(cpus)
}

fn invalid_cpu_list(value: &str) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidInput,
        format!("invalid or repeated CPU in list {value:?}"),
    )
}

fn validate_pools(configurations: &[DecoderPoolConfig]) -> io::Result<Vec<(&DecoderPoolConfig, Vec<usize>)>> {
    if configurations.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "at least one decoder pool is required",
        ));
    }
    let mut names = HashSet::new();
    let mut assigned = HashSet::new();
    let mut parsed = Vec::new();
    for (index, configuration) in configurations.iter().enumerate() {
        let name = if configuration.name.is_empty() {
            format!("pool-{index}")
        } else {
            configuration.name.clone()
        };
        if !names.insert(name) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "decoder pool names must be unique",
            ));
        }
        let cpus = parse_cpus(&configuration.cpus)?;
        if configuration.max_initializations == 0 || configuration.max_initializations > cpus.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "initialization capacity must be between one and the pool size",
            ));
        }
        let mut node = None;
        for &cpu in &cpus {
            if !assigned.insert(cpu) {
                return Err(io::Error::new(io::ErrorKind::InvalidInput, "decoder pool CPU lists overlap"));
            }
            let current = numa_node(cpu)?;
            if let Some(previous) = node {
                if previous != current {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "each decoder pool must stay within one NUMA node",
                    ));
                }
            } else {
                node = Some(current);
            }
        }
        parsed.push((configuration, cpus));
    }
    Ok(parsed)
}

pub(crate) fn numa_node(cpu: usize) -> io::Result<Option<usize>> {
    #[cfg(target_os = "linux")]
    {
        for entry in std::fs::read_dir(format!("/sys/devices/system/cpu/cpu{cpu}"))? {
            let entry = entry?;
            let name = entry.file_name();
            if let Some(node) = name.to_str().and_then(|name| name.strip_prefix("node")) {
                return node
                    .parse()
                    .map(Some)
                    .map_err(|_| io::Error::other("invalid NUMA node identifier"));
            }
        }
        Ok(None)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = cpu;
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "CPU-list decoder pools currently require Linux",
        ))
    }
}

fn bind_cpu(cpu: usize) -> io::Result<()> {
    #[cfg(target_os = "linux")]
    {
        // cpu_set_t is an integer bitset; CPU_SET is only called with an in-range index.
        let mut mask: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        if cpu >= usize::try_from(libc::CPU_SETSIZE).unwrap() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "CPU exceeds the supported affinity mask",
            ));
        }
        let result = unsafe {
            libc::CPU_ZERO(&mut mask);
            libc::CPU_SET(cpu, &mut mask);
            libc::sched_setaffinity(0, std::mem::size_of_val(&mask), &raw const mask)
        };
        if result == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error())
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = cpu;
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "CPU-list decoder pools currently require Linux",
        ))
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/pinned_pools_test.rs"]
pub(crate) mod tests;
