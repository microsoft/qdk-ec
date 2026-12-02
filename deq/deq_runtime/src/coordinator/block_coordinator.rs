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
    /// Maximum dataflow tasks per CPU batch, 1-256 (default
    /// [`DEFAULT_BATCH_SIZE`]). Ready tasks are first spread over free worker
    /// slots; batches fill only when tasks outnumber the slots.
    pub batch_size: usize,
    /// Reject programs exceeding this number of distinct decoder templates
    /// (default [`DEFAULT_MAX_TEMPLATES`]).
    pub max_templates: usize,
    /// Registered gadgets kept in flight, a power of two of at least 4. A
    /// quarter of them are kept for references between gadgets, which may span
    /// no more than that, and the program may run about half of them ahead of
    /// decoding; either beyond fails the shot. The default
    /// ([`DEFAULT_SLOTS`]) suits brickwall-like programs up to a few thousand
    /// patches wide.
    pub slots: usize,
    /// Measurement ring capacity in bits (a power of two, at least 64), for
    /// the measurements of every gadget in `slots`. Unset, it holds `slots`
    /// gadgets of the library's largest type. The rings are allocated at the
    /// first reset and reused by every shot.
    pub ring_bits: Option<usize>,
}

impl Default for BlockCoordinatorConfig {
    fn default() -> Self {
        Self {
            worker_threads: 0,
            cpus: "auto".into(),
            idle_spin_us: None,
            batch_size: DEFAULT_BATCH_SIZE,
            max_templates: DEFAULT_MAX_TEMPLATES,
            slots: DEFAULT_SLOTS,
            ring_bits: None,
        }
    }
}

/// Dataflow tasks per CPU batch by default: enough to amortize handing a
/// backlog to the workers, few enough that one batch does not hold back the
/// tasks queued behind it.
pub const DEFAULT_BATCH_SIZE: usize = 8;

/// Distinct decoder templates allowed by default. Templates are never evicted,
/// so this bounds their memory for programs whose windows do not repeat.
pub const DEFAULT_MAX_TEMPLATES: usize = 2048;

/// Gadgets kept in flight by default: 16,384 of history covers the brickwall's
/// references, about 4.5 gadgets per patch of width, up to a few thousand
/// patches, and leaves room for more than 30,000 gadgets ahead of decoding.
pub const DEFAULT_SLOTS: usize = 1 << 16;

/// Idle polling on dedicated CPUs: longer than the gaps between a running
/// program's measurements, so busy workers never sleep, yet an idle
/// coordinator stops using its CPUs within a second.
pub const DEDICATED_IDLE_SPIN_US: u64 = 1_000_000;

/// A measurement ring holding `slots` gadgets of `largest` measurements.
fn ring_bits_for(slots: usize, largest: usize) -> usize {
    slots.saturating_mul(largest).max(64).next_power_of_two()
}

pub struct BlockCoordinator {
    config: BlockCoordinatorConfig,
    decoder: DynDecoder,
    pool: Arc<executor::Executor>,
    owner_cpus: Option<Vec<usize>>,
    planner_cpus: Option<Vec<usize>>,
    idle_spin: std::time::Duration,
    lifecycle: tokio::sync::Mutex<()>,
    /// The shot configuration, once a library provided the types.
    program: Mutex<Option<Arc<stream::StreamConfig>>>,
    templates: stream::TemplateCache,
    epoch: Mutex<Option<Arc<stream::StreamEpoch>>>,
    shot: Mutex<Option<Arc<stream::StreamedShot>>>,
}

impl BlockCoordinator {
    /// Construct a block coordinator.
    ///
    /// # Panics
    /// Panics for unsupported configuration or if its CPU pool cannot start.
    #[must_use]
    pub fn new(value: serde_json::Value, decoder: DynDecoder) -> Self {
        let mut config: BlockCoordinatorConfig =
            serde_json::from_value(value).expect("invalid block coordinator configuration");
        let plan = crate::misc::topology::default_plan();
        if config.worker_threads == 0 {
            config.worker_threads = plan.as_ref().map_or_else(
                |_| std::thread::available_parallelism().map_or(1, |count| count.get().div_ceil(2)),
                |plan| plan.block_worker_threads,
            );
        }
        let cpus: Option<Vec<usize>> = match config.cpus.as_str() {
            "inherit" => None,
            "auto" => plan.ok().map(|plan| plan.frontend_cpus),
            list => Some(crate::misc::topology::parse_cpus(list).expect("invalid block coordinator CPU list")),
        };
        assert!(
            config.worker_threads > 0 && config.worker_threads <= 1024,
            "invalid block worker count"
        );
        assert!(config.batch_size > 0 && config.batch_size <= 256, "invalid block batch size");
        assert!(config.max_templates > 0, "block template limit must be positive");
        assert!(
            config.slots.is_power_of_two() && config.slots >= 4,
            "block slots must be a power of two of at least 4"
        );
        assert!(
            config.ring_bits.is_none_or(|bits| bits.is_power_of_two() && bits >= 64),
            "block ring_bits must be a power of two of at least 64"
        );
        let dedicated = cpus.as_ref().is_some_and(|cpus| cpus.len() > config.worker_threads);
        let idle_spin_us = *config
            .idle_spin_us
            .get_or_insert(if dedicated { DEDICATED_IDLE_SPIN_US } else { 0 });
        let idle_spin = std::time::Duration::from_micros(idle_spin_us);
        config.cpus = cpus
            .as_deref()
            .map_or_else(|| "inherit".into(), crate::misc::topology::format_cpus);
        // The planner does not poll; with enough CPUs it gets those beyond
        // the owner and workers.
        let spinners = config.worker_threads + 1;
        let (owner_cpus, planner_cpus) = match &cpus {
            Some(cpus) if cpus.len() >= spinners + 2 => (Some(cpus[..spinners].to_vec()), Some(cpus[spinners..].to_vec())),
            cpus => (cpus.clone(), cpus.clone()),
        };
        let pool = executor::Executor::new(config.worker_threads, owner_cpus.clone(), idle_spin)
            .expect("cannot create block CPU pool");
        Self {
            config,
            decoder,
            pool: Arc::new(pool),
            owner_cpus,
            planner_cpus,
            idle_spin,
            lifecycle: tokio::sync::Mutex::new(()),
            program: Mutex::new(None),
            templates: stream::TemplateCache::default(),
            epoch: Mutex::new(None),
            shot: Mutex::new(None),
        }
    }

    fn current_shot(&self) -> Result<Arc<stream::StreamedShot>, Status> {
        self.shot
            .lock()
            .unwrap()
            .clone()
            .ok_or_else(|| Status::failed_precondition("reset starts each shot after the library is loaded"))
    }

    async fn stop_shot(&self) {
        let shot = self.shot.lock().unwrap().take();
        if let Some(shot) = shot {
            let _ = tokio::task::spawn_blocking(move || shot.stop()).await;
        }
    }

    async fn start_shot(&self, config: &Arc<stream::StreamConfig>) -> Result<(), Status> {
        self.stop_shot().await;
        let epoch = {
            let mut epoch = self.epoch.lock().unwrap();
            match epoch.as_ref() {
                Some(rings) if rings.claim() => Arc::clone(rings),
                _ => {
                    let rings = Arc::new(stream::StreamEpoch::new(config.slots, config.ring_bits));
                    rings.claim();
                    *epoch = Some(Arc::clone(&rings));
                    rings
                }
            }
        };
        let shot = stream::StreamedShot::start(config, &self.pool, &self.decoder, &self.templates, epoch)
            .map_err(Status::internal)?;
        *self.shot.lock().unwrap() = Some(Arc::new(shot));
        Ok(())
    }

    pub async fn cancel_pending(&self) {
        self.stop_shot().await;
    }
}

#[tonic::async_trait]
impl Coordinator for BlockCoordinator {
    type DecodeBatchStream = coordinator::ReadoutStream;

    async fn load_library(&self, request: Request<bin::Library>) -> Result<Response<()>, Status> {
        let _lifecycle = self.lifecycle.lock().await;
        if self.program.lock().unwrap().is_some() {
            return Err(Status::already_exists(
                "block coordinator types are immutable; create a new coordinator to replace them",
            ));
        }
        let library = request.into_inner();
        let types = stream::ProgramTypes::new(&library).map_err(Status::invalid_argument)?;
        let config = Arc::new(stream::StreamConfig {
            types: Arc::new(types),
            slots: self.config.slots,
            ring_bits: self.config.ring_bits.unwrap_or_else(|| {
                let largest = library
                    .gadget_types
                    .iter()
                    .map(|kind| kind.measurements.len())
                    .max()
                    .unwrap_or(0);
                ring_bits_for(self.config.slots, largest)
            }),
            worker_threads: self.config.worker_threads,
            batch_size: self.config.batch_size,
            max_templates: self.config.max_templates,
            owner_cpus: self.owner_cpus.clone(),
            planner_cpus: self.planner_cpus.clone(),
            idle_spin: self.idle_spin,
        });
        *self.program.lock().unwrap() = Some(config);
        Ok(Response::new(()))
    }

    async fn reset(&self, request: Request<coordinator::ResetRequest>) -> Result<Response<()>, Status> {
        let flags = request.into_inner();
        if flags.reset_library || flags.reset_decoder_service {
            return Err(Status::invalid_argument(
                "block coordinator reset retains its immutable library and decoder templates",
            ));
        }
        let _lifecycle = self.lifecycle.lock().await;
        let config = self.program.lock().unwrap().clone();
        match config {
            Some(config) => self.start_shot(&config).await?,
            None => self.stop_shot().await,
        }
        Ok(Response::new(()))
    }

    async fn execute(&self, request: Request<bin::Instruction>) -> Result<Response<coordinator::ExecuteResponse>, Status> {
        let ids = self.current_shot()?.execute(vec![request.into_inner()])?;
        Ok(Response::new(coordinator::ExecuteResponse { id: ids[0] }))
    }

    async fn execute_batch(
        &self,
        request: Request<coordinator::InstructionBatch>,
    ) -> Result<Response<coordinator::ExecuteBatchResponse>, Status> {
        let ids = self.current_shot()?.execute(request.into_inner().instructions)?;
        Ok(Response::new(coordinator::ExecuteBatchResponse { ids }))
    }

    async fn decode(&self, request: Request<coordinator::Outcomes>) -> Result<Response<coordinator::Readouts>, Status> {
        let shot = self.current_shot()?;
        let (sender, receiver) = tokio::sync::oneshot::channel();
        shot.submit(vec![(request.into_inner(), stream::Reply::One(sender))])?;
        receiver
            .await
            .unwrap_or_else(|_| Err(Status::aborted(shot.error())))
            .map(Response::new)
    }

    async fn decode_batch(
        &self,
        request: Request<coordinator::OutcomesBatch>,
    ) -> Result<Response<Self::DecodeBatchStream>, Status> {
        let shot = self.current_shot()?;
        let outcomes = request.into_inner().outcomes;
        let count = outcomes.len();
        let (sender, receiver) = tokio::sync::mpsc::unbounded_channel();
        shot.submit(
            outcomes
                .into_iter()
                .map(|outcomes| (outcomes, stream::Reply::Batch(sender.clone())))
                .collect(),
        )?;
        drop(sender);
        let readouts = futures_util::stream::unfold((receiver, count, shot), |(mut receiver, remaining, shot)| async move {
            if remaining == 0 {
                return None;
            }
            Some(match receiver.recv().await {
                Some(readouts) => (readouts, (receiver, remaining - 1, shot)),
                None => (Err(Status::aborted(shot.error())), (receiver, 0, shot)),
            })
        });
        Ok(Response::new(Box::pin(readouts)))
    }

    async fn unload(&self, _: Request<coordinator::UnloadLibrary>) -> Result<Response<()>, Status> {
        Err(Status::unimplemented(
            "block coordinator programs are immutable until coordinator destruction",
        ))
    }

    async fn get_memory_stats(&self, _: Request<()>) -> Result<Response<coordinator::MemoryStats>, Status> {
        let count = self
            .shot
            .lock()
            .unwrap()
            .as_ref()
            .map_or(0, |shot| u64::try_from(shot.executed()).unwrap());
        Ok(Response::new(coordinator::MemoryStats {
            automatic_collection: false,
            persistent_decoder: true,
            gadgets: count,
            check_models: count,
            error_models: count,
            frame_gadgets: count,
            ..Default::default()
        }))
    }
}

#[cfg(all(test, feature = "mwpm"))]
pub(crate) mod tests;
