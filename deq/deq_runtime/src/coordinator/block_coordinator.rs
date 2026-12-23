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
//! program with more live gadgets than `slots` fails the shot. A gadget is live
//! until it is decoded and no later gadget can read it, so a patch may wait for
//! its next gadget however long.
//!
//! Each gadget's window decodes the checks its errors touch: its own block and
//! the later blocks they reach. It commits only the gadget's own errors.
//! Errors of later gadgets touching those checks are projected onto the
//! window, ignoring their checks outside it; earlier gadgets' corrections are
//! immutable dependencies. A window is planned as soon as its checks and every
//! error touching them have arrived (see the `planner` module), so the
//! client's lead in executing the program, not a fixed lookahead, determines
//! how early it is ready. Frames are published only after every input frame and owned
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

mod constants;
mod dataflow;
mod executor;
mod frame;
mod owner;
mod planner;
mod plans;
mod profile;
mod shot;
mod slots;
mod tasks;
mod types;

pub use constants::{DEDICATED_IDLE_SPIN_US, DEFAULT_MAX_TEMPLATES, DEFAULT_SLOTS};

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
    /// than workers, each worker and the owner get a CPU of their own and the
    /// planner the remainder.
    pub cpus: String,
    /// Microseconds idle workers and the dataflow owner poll for work before
    /// sleeping, as decoder pools' `idle_spin_us` (0 sleeps at once). Polling
    /// avoids OS wakeup and CPU idle-state exit latency but uses the CPU.
    /// Unset polls for [`DEDICATED_IDLE_SPIN_US`] when each worker and the
    /// owner get a CPU of their own, and sleeps at once otherwise.
    pub idle_spin_us: Option<u64>,
    /// Reject programs exceeding this number of distinct decoder templates
    /// (default [`DEFAULT_MAX_TEMPLATES`]). Windows share a template when
    /// their read checks have the same counts, their own errors the same type
    /// and placement, and the other error models touching them add the same
    /// hyperedges, whatever those models' types. Error models of gadgets
    /// outside the window, such as its successors' other predecessors,
    /// committed or not, add one boundary hyperedge on each check their errors
    /// touch. The limit also bounds the distinct placements of those models.
    pub max_templates: usize,
    /// Gadgets live at once, each holding the measurements of the library's
    /// largest type. A gadget is live from its execution until it is decoded
    /// and no later gadget can read it: the last gadgets of each patch stay
    /// live however long the patch waits for its next gadget. More live
    /// gadgets fail the shot. The default ([`DEFAULT_SLOTS`]) suits
    /// brickwall-like programs up to about 8,000 patches wide.
    pub slots: usize,
}

impl Default for BlockCoordinatorConfig {
    fn default() -> Self {
        Self {
            worker_threads: 0,
            cpus: "auto".into(),
            idle_spin_us: None,
            max_templates: DEFAULT_MAX_TEMPLATES,
            slots: DEFAULT_SLOTS,
        }
    }
}

/// A readout history for conditional corrections reading up to
/// [`constants::READOUT_LOOKBACK`] readouts back, while `slots` live gadgets of
/// up to `readouts` readouts each may record theirs; `None` beyond
/// [`constants::MAX_READOUT_HISTORY`] readouts.
fn readout_history(slots: usize, readouts: usize) -> Option<usize> {
    let history = constants::READOUT_LOOKBACK
        .saturating_add(slots.saturating_mul(readouts))
        .checked_next_power_of_two()?;
    u64::try_from(history)
        .is_ok_and(|history| history <= constants::MAX_READOUT_HISTORY)
        .then_some(history)
}

pub struct BlockCoordinator {
    config: BlockCoordinatorConfig,
    decoder: DynDecoder,
    workers: Arc<executor::Executor>,
    owner_cpus: Option<Vec<usize>>,
    planner_cpus: Option<Vec<usize>>,
    idle_spin: std::time::Duration,
    lifecycle: tokio::sync::Mutex<()>,
    /// The shot configuration, once a library provided the types.
    shot_config: Mutex<Option<Arc<shot::ShotConfig>>>,
    templates: plans::TemplateCache,
    slots: Mutex<Option<Arc<slots::Slots>>>,
    shot: Mutex<Option<Arc<shot::Shot>>>,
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
        assert!(config.max_templates > 0, "block template limit must be positive");
        assert!(config.slots > 0, "block slots must be positive");
        // With a CPU for each worker and the owner, each polls on its own, keeping
        // its caches; the planner, which does not poll, gets the rest. With
        // fewer, they share the CPUs and sleep when idle.
        let workers = config.worker_threads;
        let dedicated = cpus.as_ref().filter(|cpus| cpus.len() >= workers + 2);
        let idle_spin_us = *config
            .idle_spin_us
            .get_or_insert(if dedicated.is_some() { DEDICATED_IDLE_SPIN_US } else { 0 });
        let idle_spin = std::time::Duration::from_micros(idle_spin_us);
        config.cpus = cpus
            .as_deref()
            .map_or_else(|| "inherit".into(), crate::misc::topology::format_cpus);
        let (worker_cpus, owner_cpus, planner_cpus) = match dedicated {
            Some(cpus) => (
                executor::Placement::Each(cpus[..workers].to_vec()),
                Some(vec![cpus[workers]]),
                Some(cpus[workers + 1..].to_vec()),
            ),
            None => (
                cpus.clone().map_or(executor::Placement::Inherit, executor::Placement::Shared),
                cpus.clone(),
                cpus.clone(),
            ),
        };
        let pool = executor::Executor::new(workers, worker_cpus, idle_spin).expect("cannot create block CPU pool");
        Self {
            config,
            decoder,
            workers: Arc::new(pool),
            owner_cpus,
            planner_cpus,
            idle_spin,
            lifecycle: tokio::sync::Mutex::new(()),
            shot_config: Mutex::new(None),
            templates: plans::TemplateCache::default(),
            slots: Mutex::new(None),
            shot: Mutex::new(None),
        }
    }

    fn current_shot(&self) -> Result<Arc<shot::Shot>, Status> {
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

    async fn start_shot(&self, config: &Arc<shot::ShotConfig>) -> Result<(), Status> {
        self.stop_shot().await;
        let slots = {
            let mut kept = self.slots.lock().unwrap();
            match kept.as_ref() {
                Some(slots) if slots.claim() => Arc::clone(slots),
                _ => {
                    let slots = Arc::new(slots::Slots::new(config.slots, config.stride, config.readout_history));
                    slots.claim();
                    *kept = Some(Arc::clone(&slots));
                    slots
                }
            }
        };
        let shot =
            shot::Shot::start(config, &self.workers, &self.decoder, &self.templates, slots).map_err(Status::internal)?;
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
        if self.shot_config.lock().unwrap().is_some() {
            return Err(Status::already_exists(
                "block coordinator types are immutable; create a new coordinator to replace them",
            ));
        }
        let library = request.into_inner();
        let types = types::LibraryTypes::new(&library).map_err(Status::invalid_argument)?;
        let largest = |count: fn(&bin::GadgetType) -> usize| library.gadget_types.iter().map(count).max().unwrap_or(0);
        let readouts = largest(|kind| kind.readouts.len());
        let readout_history = readout_history(self.config.slots, readouts).ok_or_else(|| {
            Status::invalid_argument(format!(
                "{} slots of up to {readouts} readouts exceed the readout history limit",
                self.config.slots
            ))
        })?;
        let config = Arc::new(shot::ShotConfig {
            types: Arc::new(types),
            slots: self.config.slots,
            stride: largest(|kind| kind.measurements.len()).div_ceil(8).max(1),
            readout_history,
            worker_threads: self.config.worker_threads,
            max_templates: self.config.max_templates,
            owner_cpus: self.owner_cpus.clone(),
            planner_cpus: self.planner_cpus.clone(),
            idle_spin: self.idle_spin,
        });
        *self.shot_config.lock().unwrap() = Some(config);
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
        let config = self.shot_config.lock().unwrap().clone();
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
        shot.submit(vec![(request.into_inner(), shot::Reply::One(sender))])?;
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
                .map(|outcomes| (outcomes, shot::Reply::Batch(sender.clone())))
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
            persistent_decoder: true,
            gadgets: count,
            check_models: count,
            error_models: count,
            frame_gadgets: count,
            ..Default::default()
        }))
    }
}

#[cfg(test)]
#[cfg(feature = "mwpm")]
pub(crate) mod tests;
